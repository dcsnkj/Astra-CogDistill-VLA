"""XPolicyLab policy: Astra-CogDistill (reasoning / cognitive / action) on RoboDojo.

Bridges two different action representations:

  OUR MODEL emits a compact *tool-call JSON*, e.g.
      {"phase":"contact","failure_detected":false,...,"observed":"...","why":"...",
       "plan":"...","command":"move_delta","arm":"B","args":{"dpos":[0,0,0.09]},
       "intent":"retreat"}

  ROBODOJO requires per-arm absolute arrays, validated by
  `EvalEnv.validate_action_dict` against `_robot_info.json` (dual_x5 ->
  arm_dim [6,6], ee_dim [1,1]). For bi-manual robots the legal keys are:
      left_ee_pose:7, right_ee_pose:7, left_ee_joint_state:1,
      right_ee_joint_state:1, left_arm_joint_state:6, right_arm_joint_state:6

So this file keeps a *stateful integrator*: it tracks the last commanded
``ee_pose`` (7-D: xyz + quaternion wxyz) and gripper opening per arm, and turns
each tool call into an absolute target by adding its delta. That is the only
faithful mapping — the dataset's `move_ee.position` is often relative to a
measured point (`at`), and `move_delta.dpos` is explicitly a delta.

HONEST LIMIT: the mapping from "discrete tool call" to "continuous 7-D pose"
is an engineering bridge we wrote, NOT something the checkpoint was trained to
output. It is the main source of sim-vs-offline divergence and is called out in
the README and in the report. The model itself is unchanged.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate

POLICY_DIR = Path(__file__).resolve().parent
ACTION_CMDS = {"move_ee", "move_delta", "move_joints", "home", "gripper", "hold"}
ARM_ALIASES = {"L": "left", "R": "right", "B": "both",
               "left": "left", "right": "right", "both": "both"}
# neutral quaternion (w,x,y,z) = identity; kept when a call carries no rotation
IDENTITY_QUAT = [1.0, 0.0, 0.0, 0.0]


def _find_json_objects(text: str):
    """Yield every top-level {...} that parses, tolerating chatter around it."""
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        yield json.loads(text[start:i + 1])
                    except Exception:
                        pass
                    start = None


def _find_action(text: str):
    """Locate the action object inside the model's output."""
    def walk(o):
        if isinstance(o, dict):
            if o.get("command") in ACTION_CMDS:
                return o
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r is not None:
                    return r
        return None

    for obj in _find_json_objects(text):
        got = walk(obj)
        if got is not None:
            return got
    return None


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.cfg = dict(model_cfg or {})
        self.mode = str(self.cfg.get("mode") or "reasoning")
        self.adapter_dir = self.cfg.get("adapter_path")
        self.base_model = self.cfg.get("base_model") or "Qwen/Qwen3-VL-4B-Instruct"
        self.device = str(self.cfg.get("device") or "cuda:0")
        self.max_new_tokens = int(self.cfg.get("max_new_tokens") or 192)
        self.img_size = int(self.cfg.get("img_size") or 336)
        self.arm_count = 2  # dual_x5

        # --- stateful integrator (per arm) ---
        self.reset()

        self._load()

    # ------------------------------------------------------------------ model
    def _load(self):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        sys.path.insert(0, str(POLICY_DIR))
        from adapter_loader import load_adapter  # shipped next to this file

        if not self.adapter_dir:
            raise FileNotFoundError("adapter_path is required in deploy.yml")
        if not os.path.isdir(self.adapter_dir):
            raise FileNotFoundError(f"adapter_path not found: {self.adapter_dir}")

        self._torch = torch
        self.proc = AutoProcessor.from_pretrained(self.base_model)
        base = AutoModelForImageTextToText.from_pretrained(
            self.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        self.model = load_adapter(base, self.adapter_dir).to(self.device).eval()
        print(f"[astra] loaded adapter={self.adapter_dir} mode={self.mode} "
              f"device={self.device}", flush=True)

    # -------------------------------------------------------------- lifecycle
    def reset(self):
        """Reset per-episode state: arms start at a neutral target."""
        self.pose = {0: [0.0, 0.0, 0.0] + list(IDENTITY_QUAT),
                     1: [0.0, 0.0, 0.0] + list(IDENTITY_QUAT)}
        self.grip = {0: 1.0, 1: 1.0}     # 1.0 = open, 0.0 = closed
        self.last_obs = None
        self.history = []
        self.n_calls = 0

    def update_obs(self, obs):
        self.last_obs = obs

    def update_obs_batch(self, obs_list):
        self.last_obs = obs_list[0] if obs_list else None

    # ------------------------------------------------------------ observation
    def _pick_images(self, obs):
        """RoboDojo gives vision[cam][color]; we need <=3 views, fixed order."""
        vision = (obs or {}).get("vision") or {}
        prefs = ["head", "top", "front", "left_wrist", "right_wrist",
                 "wrist", "cam_high", "cam_left_wrist", "cam_right_wrist"]
        names = [n for n in prefs if n in vision]
        if not names:
            names = sorted(vision.keys())[:3]
        imgs = []
        for n in names[:3]:
            cam = vision.get(n) or {}
            arr = cam.get("color")
            if arr is None:
                continue
            arr = np.asarray(arr)
            if arr.ndim != 3 or arr.shape[-1] < 3:
                continue
            from PIL import Image
            imgs.append(Image.fromarray(arr[:, :, :3].astype(np.uint8))
                        .resize((self.img_size, self.img_size)))
        return imgs

    def _instruction(self, obs):
        for k in ("task_instruction", "instruction", "instructions"):
            v = (obs or {}).get(k)
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            if v:
                return str(v)
        return ""

    def _build_prompt(self, obs):
        """MUST match src_r3/dataset.build_prompt exactly (train == inference)."""
        sys.path.insert(0, str(POLICY_DIR))
        from dataset import build_prompt
        hist = self.history[-3:]
        return build_prompt(self._instruction(obs), hist, self.mode)

    # -------------------------------------------------------------- inference
    def _infer(self, obs):
        torch = self._torch
        imgs = self._pick_images(obs)
        prompt = self._build_prompt(obs)
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
        txt = self.proc.apply_chat_template([{"role": "user", "content": content}],
                                            tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[txt], images=imgs or None, return_tensors="pt").to(self.device)
        with torch.no_grad():
            g = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                    do_sample=False)
        out = self.proc.tokenizer.decode(g[0][enc["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        act = _find_action(out)
        self.n_calls += 1
        self.history.append({"command": (act or {}).get("command"),
                             "args": (act or {}).get("args"),
                             "intent": (act or {}).get("intent")})
        return act, out

    # ------------------------------------------------- tool-call -> ee_pose
    def _arm_indices(self, arm):
        a = ARM_ALIASES.get(str(arm).strip(), "both")
        return [0, 1] if a == "both" else ([0] if a == "left" else [1])

    def _apply(self, act):
        """Integrate one tool call into absolute per-arm targets."""
        cmd = (act or {}).get("command")
        args = (act or {}).get("args") or {}
        idxs = self._arm_indices((act or {}).get("arm"))

        if cmd == "move_delta":
            d = args.get("dpos") or [0, 0, 0]
            for i in idxs:
                for k in range(3):
                    self.pose[i][k] += _f(d[k]) if k < len(d) else 0.0

        elif cmd == "move_ee":
            # position may be absolute; `at` marks "relative to a measured point",
            # which we cannot resolve without the measurement -> treat as delta.
            p = args.get("position") or [0, 0, 0]
            relative = bool(args.get("at"))
            for i in idxs:
                for k in range(3):
                    v = _f(p[k]) if k < len(p) else 0.0
                    self.pose[i][k] = (self.pose[i][k] + v) if relative else v
            rot = args.get("rotation")
            if isinstance(rot, (list, tuple)) and len(rot) == 4:
                for i in idxs:
                    self.pose[i][3:7] = [_f(x) for x in rot]

        elif cmd == "gripper":
            a = str(args.get("action") or "").lower()
            if a in ("close", "grasp", "closed"):
                for i in idxs:
                    self.grip[i] = 0.0
            elif a in ("open", "release", "opened"):
                for i in idxs:
                    self.grip[i] = 1.0
            elif "width_mm" in args:
                for i in idxs:
                    self.grip[i] = float(np.clip(_f(args["width_mm"]) / 100.0, 0.0, 1.0))

        elif cmd == "home":
            for i in idxs:
                self.pose[i] = [0.0, 0.0, 0.0] + list(IDENTITY_QUAT)
                self.grip[i] = 1.0

        elif cmd in ("move_joints", "hold"):
            # joint-space commands and no-ops carry no ee target: keep the last
            # pose so the env receives a valid, non-jumping action.
            pass

    def _action_dict(self):
        """Build the exact key set RoboDojo's validate_action_dict accepts."""
        left, right = self.pose[0], self.pose[1]
        return {
            "left_ee_pose": np.asarray(left, dtype=np.float64),
            "right_ee_pose": np.asarray(right, dtype=np.float64),
            "left_ee_joint_state": np.asarray([self.grip[0]], dtype=np.float64),
            "right_ee_joint_state": np.asarray([self.grip[1]], dtype=np.float64),
        }

    # ------------------------------------------------------------------ public
    def get_action(self):
        act, raw = self._infer(self.last_obs)
        self._apply(act)
        ad = self._action_dict()
        ad["_raw_output"] = raw
        ad["_parsed"] = act is not None
        return ad

    def get_action_batch(self, env_idx_list=None):
        # One env per policy server is the supported RoboDojo deployment
        # (eval_policy.sh passes num_envs from the sim config); for >1 env we
        # would need per-env integrator state. Refuse rather than mix them.
        n = len(env_idx_list) if env_idx_list else 1
        if n > 1:
            raise NotImplementedError(
                f"astra policy supports one env per server, got {n}; "
                "run num_envs=1 or one server per env")
        return [self.get_action()]

    def on_trial_end(self, result=None):
        print(f"[astra] trial end calls={self.n_calls} result={result}", flush=True)
