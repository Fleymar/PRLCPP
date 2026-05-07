"""
GigaLearn Bot — RLBot v5
Charge un checkpoint GigaLearnCPP (.lt TorchScript) et reproduit AdvancedObs.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from typing import override
except ImportError:
    def override(f): return f

from rlbot.flat import ControllerState, GamePacket
from rlbot.managers import Bot
from rlbot_flatbuffers import AirState

# ── Coefficients identiques à AdvancedObs.h ──────────────────────────────────
POS_COEF     = np.float32(1.0 / 5000.0)
VEL_COEF     = np.float32(1.0 / 2300.0)
ANG_VEL_COEF = np.float32(1.0 / 3.0)

INV = np.array([-1.0, -1.0, 1.0], dtype=np.float32)

# ── 90-action lookup table (identique à DefaultAction dans GigaLearnCPP) ─────
def _make_lookup_table() -> np.ndarray:
    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = int(jump == 1 and (pitch != 0 or yaw != 0 or roll != 0))
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float32)

LOOKUP_TABLE = _make_lookup_table()  # (90, 8)


def _run_sequential(module, x: torch.Tensor) -> torch.Tensor:
    """Run a C++-saved nn::Sequential whose children have no scripted forward."""
    for child in module.children():
        params = dict(child.named_parameters())
        if not params:
            x = F.relu(x)
        elif params["weight"].dim() == 2:
            x = F.linear(x, params["weight"], params.get("bias"))
        else:
            w = params["weight"]
            x = F.layer_norm(x, [w.shape[0]], w, params.get("bias"))
    return x


def _euler_to_rotmat(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Matrice de rotation 3×3 [forward, right, up] — convention RocketSim."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)
    cr, sr = math.cos(roll),  math.sin(roll)
    f = np.array([cp*cy,               cp*sy,               sp    ], dtype=np.float32)
    r = np.array([cy*sp*sr - sy*cr,    sy*sp*sr + cy*cr,   -cp*sr ], dtype=np.float32)
    u = np.array([cy*sp*cr + sy*sr,    sy*sp*cr - cy*sr,    cp*cr ], dtype=np.float32)
    return np.stack([f, r, u])  # (3, 3)


def _add_player_to_obs(obs: list, player, inv: bool,
                        ball_pos: np.ndarray, ball_vel: np.ndarray) -> None:
    """Reproduit AdvancedObs::AddPlayerToObs — 29 floats."""
    ph  = player.physics
    pos = np.array([ph.location.x,         ph.location.y,         ph.location.z        ], dtype=np.float32)
    vel = np.array([ph.velocity.x,         ph.velocity.y,         ph.velocity.z        ], dtype=np.float32)
    ang = np.array([ph.angular_velocity.x, ph.angular_velocity.y, ph.angular_velocity.z], dtype=np.float32)
    rot = _euler_to_rotmat(ph.rotation.pitch, ph.rotation.yaw, ph.rotation.roll)

    if inv:
        pos = pos * INV
        vel = vel * INV
        ang = ang * INV
        rot = rot * INV[np.newaxis, :]  # inverse axes x,y des colonnes

    on_ground       = (player.air_state == AirState.OnGround)
    has_flip_or_jump = on_ground or (not player.has_double_jumped and not player.has_dodged)

    obs.extend(pos * POS_COEF)                              # 3
    obs.extend(rot[0])                                       # 3  forward
    obs.extend(rot[2])                                       # 3  up
    obs.extend(vel * VEL_COEF)                              # 3
    obs.extend(ang * ANG_VEL_COEF)                         # 3
    obs.extend((rot @ ang) * ANG_VEL_COEF)                 # 3  local ang vel
    obs.extend((rot @ (ball_pos - pos)) * POS_COEF)        # 3  local ball pos
    obs.extend((rot @ (ball_vel - vel)) * VEL_COEF)        # 3  local ball vel
    obs.append(float(player.boost) / 100.0)                 # 1
    obs.append(float(on_ground))                             # 1
    obs.append(float(has_flip_or_jump))                      # 1
    obs.append(float(player.demolished_timeout > 0))        # 1  isDemoed
    obs.append(float(player.has_jumped))                    # 1


class GigaLearnBot(Bot):
    """Bot RLBot v5 piloté par un checkpoint GigaLearnCPP."""

    policy       = None
    _shared_head = None
    _prev_action: np.ndarray = None
    _tick       : int = 0
    _controls   : ControllerState = None

    ACTION_REPEAT = 8
    ACTION_DELAY  = 7

    @override
    def initialize(self):
        self._load_policy()
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._tick        = self.ACTION_REPEAT
        self._controls    = ControllerState()

    # ── Chargement ───────────────────────────────────────────────────────────

    def _load_policy(self):
        checkpoint_dir = Path(__file__).resolve().parent.parent.parent / "checkpoints"
        step_dirs = sorted(
            [p for p in checkpoint_dir.iterdir() if p.is_dir() and p.name.isdigit()],
            key=lambda p: int(p.name),
        )
        if not step_dirs:
            raise FileNotFoundError(f"Aucun checkpoint dans {checkpoint_dir}")

        latest = step_dirs[-1]
        shared_path = latest / "SHARED_HEAD.lt"
        policy_path = latest / "POLICY.lt"

        if not policy_path.exists():
            raise FileNotFoundError(f"POLICY.lt introuvable dans {latest}")

        print(f"[GigaLearnBot] Chargement : {latest}")
        self._shared_head = torch.jit.load(str(shared_path), map_location="cpu") if shared_path.exists() else None
        self.policy       = torch.jit.load(str(policy_path), map_location="cpu")
        if self._shared_head: self._shared_head.eval()
        self.policy.eval()
        print(f"[GigaLearnBot] Prêt — {latest.name} timesteps")

    # ── Boucle principale ────────────────────────────────────────────────────

    @override
    def get_output(self, packet: GamePacket) -> ControllerState:
        if not packet.balls:
            return ControllerState()

        self._tick += 1
        if self._tick < self.ACTION_REPEAT:
            return self._controls
        self._tick = 0

        obs   = self._build_obs(packet)
        obs_t = torch.from_numpy(obs).unsqueeze(0)

        with torch.no_grad():
            if self._shared_head is not None:
                features = _run_sequential(self._shared_head, obs_t)
            else:
                features = obs_t
            logits     = _run_sequential(self.policy, features)
            action_idx = int(torch.argmax(logits, dim=-1).item())

        action            = LOOKUP_TABLE[action_idx]
        self._prev_action = action.copy()

        cs           = ControllerState()
        cs.throttle  = float(action[0])
        cs.steer     = float(action[1])
        cs.pitch     = float(action[2])
        cs.yaw       = float(action[3])
        cs.roll      = float(action[4])
        cs.jump      = bool(action[5])
        cs.boost     = bool(action[6])
        cs.handbrake = bool(action[7])

        self._controls = cs
        return cs

    # ── Construction de l'obs (reproduit AdvancedObs::BuildObs) ─────────────

    def _build_obs(self, packet: GamePacket) -> np.ndarray:
        me  = packet.players[self.index]
        inv = (me.team == 1)

        # Balle (9)
        b        = packet.balls[0].physics
        ball_pos = np.array([b.location.x, b.location.y, b.location.z], dtype=np.float32)
        ball_vel = np.array([b.velocity.x, b.velocity.y, b.velocity.z], dtype=np.float32)
        ball_ang = np.array([b.angular_velocity.x, b.angular_velocity.y, b.angular_velocity.z], dtype=np.float32)
        if inv:
            ball_pos = ball_pos * INV
            ball_vel = ball_vel * INV
            ball_ang = ball_ang * INV

        obs: list = []
        obs.extend(ball_pos * POS_COEF)
        obs.extend(ball_vel * VEL_COEF)
        obs.extend(ball_ang * ANG_VEL_COEF)

        # Action précédente (8)
        obs.extend(self._prev_action)

        # Boost pads (34) — blending timer trick de AdvancedObs
        pads = list(packet.boost_pads)
        if inv:
            pads = pads[::-1]
        for pad in pads:
            obs.append(1.0 if pad.is_active else 1.0 / (1.0 + pad.timer))

        # Self (29)
        _add_player_to_obs(obs, me, inv, ball_pos, ball_vel)

        # Coéquipiers puis adversaires (29 chacun)
        teammates_obs: list = []
        opponents_obs: list = []
        for i, player in enumerate(packet.players):
            if i == self.index:
                continue
            part: list = []
            _add_player_to_obs(part, player, inv, ball_pos, ball_vel)
            if player.team == me.team:
                teammates_obs.extend(part)
            else:
                opponents_obs.extend(part)

        obs.extend(teammates_obs)
        obs.extend(opponents_obs)

        return np.array(obs, dtype=np.float32)


if __name__ == "__main__":
    GigaLearnBot("prl/gigalearn").run()
