#include <GigaLearnCPP/Learner.h>

#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/OBSBuilders/AdvancedObs.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>

using namespace GGL;
using namespace RLGC;

constexpr float CAR_MAX_SPEED   = 2300.f;
constexpr float BALL_MAX_SPEED  = 6000.f;
constexpr float CEILING_Z       = 2044.f;
constexpr float BALL_RADIUS     = 92.75f;
constexpr float CAR_MAX_ANG_VEL = 5.5f;
constexpr float GOAL_HEIGHT     = 642.775f;

// ── Delta player quality (Liu + Align) — port exact de Python v2 ──────────────
// Remplace LiuDistReward + AlignReward absolus qui causaient le reward farming.
// Le delta récompense SE RAPPROCHER de la balle, pas juste y être.
class DeltaPlayerQualityReward : public Reward {
    static constexpr float DIST_W  = 0.25f;
    static constexpr float ALIGN_W = 0.25f;

    float _quality(Vec ballPos, Vec pos, Team team) const {
        float liu = expf(-(ballPos - pos).Length() / 1410.f);

        Vec toBall  = (ballPos - pos).Normalized();
        Vec oppGoal = (team == Team::BLUE) ? Vec{ 0, 5120, 0 } : Vec{ 0, -5120, 0 };
        Vec myGoal  = (team == Team::BLUE) ? Vec{ 0, -5120, 0 } : Vec{ 0, 5120, 0 };
        float align = 0.5f * (
            toBall.Dot((oppGoal - pos).Normalized()) -
            toBall.Dot((myGoal  - pos).Normalized())
        );

        return DIST_W * liu + ALIGN_W * align;
    }

public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        if (!player.prev) return 0.f;
        return _quality(state.ball.pos, player.pos,       player.team)
             - _quality(state.ball.pos, player.prev->pos, player.team);
    }
};

// ── Touch height: racine cubique + facteur mur (port exact Python v2) ─────────
class TouchHeightReward : public Reward {
    float _distToWall(float x, float y) const {
        return fminf(4096.f - fabsf(x), 5120.f - fabsf(y));
    }

public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        if (!player.ballTouchedStep) return 0.f;

        float avgZ    = 0.5f * (player.pos.z + state.ball.pos.z);
        float hx      = cbrtf((avgZ      - 150.f) / CEILING_Z);
        float h0      = cbrtf((0.f       - 150.f) / CEILING_Z);
        float h1      = cbrtf((CEILING_Z - 150.f) / CEILING_Z);
        float hFactor = (hx - h0) / (h1 - h0);
        hFactor       = hFactor * hFactor;

        float wallDistF = 1.f - expf(-_distToWall(player.pos.x, player.pos.y) / CAR_MAX_SPEED);
        return hFactor * (1.f + wallDistF);
    }
};

// ── Boost lose penalty (uniquement près du sol) ───────────────────────────────
class BoostLossPenalty : public Reward {
public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        if (!player.prev) return 0;
        float diff = (player.boost - player.prev->boost) / 100.f;
        if (diff >= 0) return 0;
        float heightFactor = RS_CLAMP(1.f - player.pos.z / GOAL_HEIGHT, 0.f, 1.f);
        return diff * heightFactor;
    }
};

// ── Flip reset (port Python v2 : flip_reset_w = 10.0) ────────────────────────
// Récompense quand le joueur récupère son flip en touchant la balle en l'air.
class FlipResetReward : public Reward {
public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        if (!player.ballTouchedStep || player.isOnGround || !player.prev) return 0.f;
        if (player.pos.z < 3.f * BALL_RADIUS) return 0.f;

        bool prevNoFlip = player.prev->hasFlipped || player.prev->hasDoubleJumped;
        bool nowHasFlip = !player.hasFlipped && !player.hasDoubleJumped;
        if (!prevNoFlip || !nowHasFlip) return 0.f;

        // La balle doit être approximativement au-dessus de la voiture
        Vec up     = player.rotMat.up;
        Vec toBall = (state.ball.pos - player.pos).Normalized();
        return ((-up).Dot(toBall) > 0.9f) ? 1.f : 0.f;
    }
};

// ── Boost gain sqrt (port Python v2 : boost_gain_w = 1.5) ────────────────────
// sqrt(boost_now) - sqrt(boost_prev) : favorise ramasser du boost bas plutôt
// qu'accumuler du boost déjà plein.
class BoostGainReward : public Reward {
public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        if (!player.prev) return 0.f;
        float now  = RS_CLAMP(player.boost / 100.f, 0.f, 1.f);
        float prev = RS_CLAMP(player.prev->boost / 100.f, 0.f, 1.f);
        return fmaxf(sqrtf(now) - sqrtf(prev), 0.f);
    }
};

// ── Angular velocity (port Python v2 : ang_vel_w = 0.005) ────────────────────
// Encourage les rotations en l'air (wavedash, dodges, aerials).
class AngVelReward : public Reward {
public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        return player.angVel.Length() / CAR_MAX_ANG_VEL;
    }
};

// ── Touch grass penalty (port Python v2 : touch_grass_w = 0.005) ─────────────
// Pénalise rester au sol bas — pousse à aller en l'air.
class TouchGrassPenalty : public Reward {
public:
    virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
        return (player.isOnGround && player.pos.z < BALL_RADIUS) ? -1.f : 0.f;
    }
};


EnvCreateResult EnvCreateFunc(int index) {
    std::vector<WeightedReward> rewards = {
        // Delta positioning (Liu + Align) — zero-sum 1v1 (team spirit Python v2 = 0.6, opp_scale = 1.0)
        { new ZeroSumReward(new DeltaPlayerQualityReward(), 1.0f), 1.0f   },

        // Ball toward goal — proxy exact du delta state quality Python v2 (goal_dist_w = 10.0)
        // VelocityBallToGoalReward ≈ dérivée de exp(-dist_goal/2300), zero-sum
        { new ZeroSumReward(new VelocityBallToGoalReward(), 1.0f), 1.0f   },

        // Ball touches (touch_height_w = 3.0 avec facteur mur)
        { new TouchHeightReward(),                                  3.0f   },
        // Touch accel (touch_accel_w = 0.5)
        { new TouchAccelReward(),                                   0.5f   },
        // Flip reset (flip_reset_w = 10.0)
        { new FlipResetReward(),                                   10.0f   },

        // Boost management (boost_gain_w = 1.5, boost_lose_w = 0.8)
        { new BoostGainReward(),                                    1.5f   },
        { new BoostLossPenalty(),                                   0.8f   },

        // Aerial encouragement (ang_vel_w = 0.005)
        { new AngVelReward(),                                       0.005f },
        // Ground penalty (touch_grass_w = 0.005)
        { new TouchGrassPenalty(),                                  0.005f },

        // Events (demo_w = 8.0, goal_w = 10.0)
        { new ZeroSumReward(new DemoReward(), 0.5f),                8.0f   },
        { new GoalReward(-1.f),                                    10.0f   },
    };

    std::vector<TerminalCondition*> terminalConditions = {
        new NoTouchCondition(15),
        new GoalScoreCondition(),
    };

    auto arena = Arena::Create(GameMode::SOCCAR);
    arena->AddCar(Team::BLUE);
    arena->AddCar(Team::ORANGE);

    StateSetter* stateSetter = (index % 4 == 0)
        ? (StateSetter*)new RandomState(true, true, false)
        : (StateSetter*)new KickoffState();

    EnvCreateResult result = {};
    result.actionParser       = new DefaultAction();
    result.obsBuilder         = new AdvancedObs();
    result.stateSetter        = stateSetter;
    result.terminalConditions = terminalConditions;
    result.rewards            = rewards;
    result.arena              = arena;

    return result;
}

void StepCallback(Learner* learner, const std::vector<GameState>& states, Report& report) {
    bool doMetrics = (rand() % 4) == 0;
    for (auto& state : states) {
        if (doMetrics) {
            for (auto& player : state.players) {
                report.AddAvg("Player/In Air",    !player.isOnGround);
                report.AddAvg("Player/Ball Touch", player.ballTouchedStep);
                report.AddAvg("Player/Speed",      player.vel.Length() / CAR_MAX_SPEED);
                report.AddAvg("Player/Boost",      player.boost);
            }
        }
        if (state.goalScored)
            report.AddAvg("Game/Goal Speed", state.ball.vel.Length() / BALL_MAX_SPEED);
    }
}

int main(int argc, char* argv[]) {
    RocketSim::Init("C:\\Users\\THIBA\\Desktop\\_Work\\PRL\\venv\\Lib\\site-packages\\rlgym\\rocket_league\\sim\\collision_meshes");

    LearnerConfig cfg = {};
    cfg.deviceType = LearnerDeviceType::GPU_CUDA;
    cfg.tickSkip   = 8;
    cfg.actionDelay = cfg.tickSkip - 1;
    cfg.numGames   = 192;

    int tsPerItr = 100'000;
    cfg.ppo.tsPerItr      = tsPerItr;
    cfg.ppo.batchSize     = tsPerItr;
    cfg.ppo.miniBatchSize = 25'000;
    cfg.ppo.epochs        = 2;

    cfg.ppo.entropyScale = 0.01f;
    cfg.ppo.gaeGamma     = 0.99f;
    cfg.ppo.policyLR     = 3e-4f;
    cfg.ppo.criticLR     = 3e-4f;

    cfg.ppo.sharedHead.layerSizes = { 256, 256 };
    cfg.ppo.policy.layerSizes     = { 256, 256, 256 };
    cfg.ppo.critic.layerSizes     = { 256, 256, 256 };

    auto optim      = ModelOptimType::ADAM;
    auto activation = ModelActivationType::RELU;
    bool layerNorm  = true;

    for (auto* head : { &cfg.ppo.policy, &cfg.ppo.critic, &cfg.ppo.sharedHead }) {
        head->optimType      = optim;
        head->activationType = activation;
        head->addLayerNorm   = layerNorm;
    }

    cfg.sendMetrics = false;
    cfg.renderMode  = false;

    Learner* learner = new Learner(EnvCreateFunc, cfg, StepCallback);
    learner->Start();

    return EXIT_SUCCESS;
}
