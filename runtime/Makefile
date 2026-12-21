# Repoch Tutorials — Makefile

# Machine-specific overrides (git-ignored)
-include Makefile.local

.PHONY: help
help: ## Show available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-35s\033[0m %s\n", $$1, $$2}'

# ─── Simple demos ───────────────────────────────────────────────────────────

SANITY_PORT ?= 8080

.PHONY: sanity-demo
sanity-demo: ## Run the NiceGUI sanity test bed (exercises every P2P stream type)
	uv run python scripts/simple_demos/sanity_demo.py \
		--port $(SANITY_PORT)

LIVE_LABEL_DEMO_PORT ?= 8081

.PHONY: live-label-demo
live-label-demo: ## Run the live-label demo bench (drive Label.start/stop/cancel)
	uv run python scripts/simple_demos/live_label_demo.py \
		--port $(LIVE_LABEL_DEMO_PORT)

# ─── DK1 ────────────────────────────────────────────────────────────────────

.PHONY: dk1-leader
dk1-leader: ## Start DK1 leader
	uv run repoch-dk1-leader \
		--port $(DK1_LEADER_PORT) \
		--name $(DK1_LEADER_NAME)

.PHONY: dk1-follower
dk1-follower: ## Start DK1 follower
	uv run repoch-dk1-follower \
		--port $(DK1_FOLLOWER_PORT) \
		--robot-name $(DK1_ROBOT_NAME) \
		--cameras '$(DK1_CAMERAS)'

.PHONY: dk1-connect-leader
dk1-connect-leader: ## Wire DK1 leader -> follower over P2P
	uv run python scripts/dk1/connect_leader.py \
		--leader-name $(DK1_LEADER_NAME) \
		--robot-name $(DK1_ROBOT_NAME)

.PHONY: dk1-teleop
dk1-teleop: ## Single-process teleop: leader + follower + connect
	uv run python scripts/dk1/teleop.py \
		--leader-port $(DK1_LEADER_PORT) \
		--follower-port $(DK1_FOLLOWER_PORT) \
		--leader-name $(DK1_LEADER_NAME) \
		--robot-name $(DK1_ROBOT_NAME) \
		--cameras '$(DK1_CAMERAS)'

# ─── DK1 (bimanual) ────────────────────────────────────────────────────────

.PHONY: dk1-left-follower
dk1-left-follower: ## Start DK1 left follower
	uv run repoch-dk1-follower \
		--port $(DK1_LEFT_FOLLOWER_PORT) \
		--robot-name $(DK1_ROBOT_NAME) \
		--arm-id left \
		--cameras '$(DK1_LEFT_CAMERAS)'

.PHONY: dk1-right-follower
dk1-right-follower: ## Start DK1 right follower
	uv run repoch-dk1-follower \
		--port $(DK1_RIGHT_FOLLOWER_PORT) \
		--robot-name $(DK1_ROBOT_NAME) \
		--arm-id right \
		--cameras '$(DK1_RIGHT_CAMERAS)'

.PHONY: dk1-left-leader
dk1-left-leader: ## Start DK1 left leader
	uv run repoch-dk1-leader \
		--port $(DK1_LEFT_LEADER_PORT) \
		--name $(DK1_LEADER_NAME) \
		--arm-id left

.PHONY: dk1-right-leader
dk1-right-leader: ## Start DK1 right leader
	uv run repoch-dk1-leader \
		--port $(DK1_RIGHT_LEADER_PORT) \
		--name $(DK1_LEADER_NAME) \
		--arm-id right

.PHONY: dk1-connect-left-leader
dk1-connect-left-leader: ## Wire DK1 left leader -> left follower over P2P
	uv run python scripts/dk1/connect_leader.py \
		--leader-name $(DK1_LEADER_NAME) \
		--robot-name $(DK1_ROBOT_NAME) \
		--arm-id left

.PHONY: dk1-connect-right-leader
dk1-connect-right-leader: ## Wire DK1 right leader -> right follower over P2P
	uv run python scripts/dk1/connect_leader.py \
		--leader-name $(DK1_LEADER_NAME) \
		--robot-name $(DK1_ROBOT_NAME) \
		--arm-id right

.PHONY: dk1-connect-leaders
dk1-connect-leaders: ## Wire both DK1 leaders -> followers over P2P
	uv run python scripts/dk1/connect_leader.py \
		--leader-name $(DK1_LEADER_NAME) \
		--robot-name $(DK1_ROBOT_NAME) \
		--arm-id left right

.PHONY: dk1-teleop-bimanual
dk1-teleop-bimanual: ## Single-process bimanual DK1 teleop
	uv run python scripts/dk1/teleop_bimanual.py \
		--left-follower-port $(DK1_LEFT_FOLLOWER_PORT) \
		--right-follower-port $(DK1_RIGHT_FOLLOWER_PORT) \
		--left-leader-port $(DK1_LEFT_LEADER_PORT) \
		--right-leader-port $(DK1_RIGHT_LEADER_PORT) \
		--robot-name $(DK1_ROBOT_NAME) \
		--leader-name $(DK1_LEADER_NAME) \
		--cameras '$(DK1_LEFT_CAMERAS)'

# ─── DK1 (grouped) ─────────────────────────────────────────────────────────

.PHONY: dk1-followers
dk1-followers: ## Start both DK1 followers
	@trap 'kill 0; wait' INT TERM; \
	$(MAKE) dk1-left-follower & \
	$(MAKE) dk1-right-follower & \
	wait

.PHONY: dk1-leaders
dk1-leaders: ## Start both DK1 leaders
	@trap 'kill 0; wait' INT TERM; \
	$(MAKE) dk1-left-leader & \
	$(MAKE) dk1-right-leader & \
	wait

.PHONY: dk1-all
dk1-all: ## Start both DK1 followers and both leaders
	@trap 'kill 0; wait' INT TERM EXIT; \
	$(MAKE) dk1-left-follower & \
	$(MAKE) dk1-right-follower & \
	$(MAKE) dk1-left-leader & \
	$(MAKE) dk1-right-leader & \
	wait

.PHONY: dk1-kill
dk1-kill: ## Kill all running DK1 processes
	@pkill -f 'repoch-dk1-(follower|leader)' 2>/dev/null || true
	@pkill -f 'repoch-inference.*dk1' 2>/dev/null || true
	@echo "All DK1 processes killed."

# ─── SO101 ───────────────────────────────────────────────────────────────────

.PHONY: so101-leader
so101-leader: ## Start SO101 leader (run so101-connect separately to wire up)
	uv run repoch-so101-leader \
		--port $(SO101_LEADER_PORT) \
		--id $(SO101_ID)

.PHONY: so101-follower
so101-follower: ## Start SO101 follower (run so101-connect separately to wire up)
	uv run repoch-so101-follower \
		--port $(SO101_FOLLOWER_PORT) \
		--id $(SO101_ID) \
		--cameras '$(SO101_CAMERAS)' \
		$(SO101_FOLLOWER_FLAGS)

.PHONY: so101-connect-leader
so101-connect-leader: ## Wire leader -> follower over P2P
	uv run python scripts/so101/connect_leader.py \
		--leader-name $(SO101_LEADER_NAME) \
		--robot-name $(SO101_ROBOT_NAME)

.PHONY: so101-connect-inference
so101-connect-inference: ## Wire inference controller <-> follower over P2P
	uv run python scripts/so101/connect_inference.py \
		--inference-name $(SO101_INFERENCE_NAME) \
		--robot-name $(SO101_ROBOT_NAME) \
		$(SO101_CONNECT_FLAGS)

.PHONY: so101-teleop
so101-teleop: ## Single-process teleop: leader + follower + connect
	uv run python scripts/so101/teleop.py \
		--leader-port $(SO101_LEADER_PORT) \
		--follower-port $(SO101_FOLLOWER_PORT) \
		--id $(SO101_ID) \
		--leader-name $(SO101_LEADER_NAME) \
		--robot-name $(SO101_ROBOT_NAME) \
		--cameras '$(SO101_CAMERAS)'

.PHONY: so101-replay
so101-replay: ## Replay a recorded actions stream to follower over P2P
	uv run python scripts/so101/replay.py \
		--session-id $(SO101_REPLAY_SESSION_ID) \
		--robot-name $(SO101_ROBOT_NAME)

# ─── Repoch Leader (leader arm + Repoch Handle) ──────────────────────────────

REPOCH_LEADER_NAME ?= repoch_leader
REPOCH_LEADER_LABEL_TEXT ?= unnamed

.PHONY: repoch-leader-setup-motors
repoch-leader-setup-motors: ## Repoch Leader: give the 4 servos IDs 1-4 on the assembled arm (once)
	uv run repoch-leader --port $(REPOCH_LEADER_PORT) --setup-motors

.PHONY: repoch-leader-calibrate
repoch-leader-calibrate: ## Repoch Leader: calibrate the servos and the handle (once per arm)
	uv run repoch-leader --port $(REPOCH_LEADER_PORT) --id $(REPOCH_LEADER_ID) --calibrate

.PHONY: repoch-leader
repoch-leader: ## Start the Repoch Leader on P2P
	uv run repoch-leader \
		--port $(REPOCH_LEADER_PORT) \
		--id $(REPOCH_LEADER_ID) \
		--name $(REPOCH_LEADER_NAME) \
		--label-text '$(REPOCH_LEADER_LABEL_TEXT)'

# ─── Repoch Follower ────────────────────────────────────────────────────────

REPOCH_FOLLOWER_NAME ?= repoch_follower
REPOCH_FOLLOWER_CAMERAS ?= {}

.PHONY: repoch-follower-setup-motors
repoch-follower-setup-motors: ## Repoch Follower: give the 6 servos IDs 1-6 on the assembled arm (once)
	uv run repoch-follower --port $(REPOCH_FOLLOWER_PORT) --setup-motors

.PHONY: repoch-follower-calibrate
repoch-follower-calibrate: ## Repoch Follower: calibrate the arm (once per arm)
	uv run repoch-follower --port $(REPOCH_FOLLOWER_PORT) --id $(REPOCH_FOLLOWER_ID) --calibrate

.PHONY: repoch-follower
repoch-follower: ## Start the Repoch Follower on P2P
	uv run repoch-follower \
		--port $(REPOCH_FOLLOWER_PORT) \
		--id $(REPOCH_FOLLOWER_ID) \
		--name $(REPOCH_FOLLOWER_NAME) \
		--cameras '$(REPOCH_FOLLOWER_CAMERAS)'

# ─── WXAI ───────────────────────────────────────────────────────────────────

.PHONY: wxai-left-follower
wxai-left-follower: ## Start wxai left follower
	uv run repoch-wxai-follower \
		--ip $(WXAI_LEFT_FOLLOWER_IP) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left \
		--cameras '$(WXAI_LEFT_CAMERAS)' \
		$(if $(WXAI_MAX_RELATIVE_TARGET),--max-relative-target $(WXAI_MAX_RELATIVE_TARGET))

.PHONY: wxai-right-follower
wxai-right-follower: ## Start wxai right follower
	uv run repoch-wxai-follower \
		--ip $(WXAI_RIGHT_FOLLOWER_IP) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id right \
		--cameras '$(WXAI_RIGHT_CAMERAS)' \
		$(if $(WXAI_MAX_RELATIVE_TARGET),--max-relative-target $(WXAI_MAX_RELATIVE_TARGET))

.PHONY: wxai-left-leader
wxai-left-leader: ## Start wxai left leader
	uv run repoch-wxai-leader \
		--ip $(WXAI_LEFT_LEADER_IP) \
		--name $(WXAI_LEADER_NAME) \
		--arm-id left

.PHONY: wxai-right-leader
wxai-right-leader: ## Start wxai right leader
	uv run repoch-wxai-leader \
		--ip $(WXAI_RIGHT_LEADER_IP) \
		--name $(WXAI_LEADER_NAME) \
		--arm-id right

.PHONY: wxai-left-follower-shared-cameras
wxai-left-follower-shared-cameras: ## Start wxai left follower with shared cameras
	uv run repoch-wxai-follower \
		--ip $(WXAI_LEFT_FOLLOWER_IP) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left \
		--cameras '$(WXAI_LEFT_CAMERAS)' \
		--shared-cameras '$(WXAI_SHARED_CAMERAS)' \
		$(if $(WXAI_MAX_RELATIVE_TARGET),--max-relative-target $(WXAI_MAX_RELATIVE_TARGET))

.PHONY: wxai-right-follower-shared-cameras
wxai-right-follower-shared-cameras: ## Start wxai right follower with shared cameras
	uv run repoch-wxai-follower \
		--ip $(WXAI_RIGHT_FOLLOWER_IP) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id right \
		--cameras '$(WXAI_RIGHT_CAMERAS)' \
		--shared-cameras '$(WXAI_SHARED_CAMERAS)' \
		$(if $(WXAI_MAX_RELATIVE_TARGET),--max-relative-target $(WXAI_MAX_RELATIVE_TARGET))

.PHONY: wxai-shared-cameras
wxai-shared-cameras: ## Start shared cameras (high, low)
	uv run python scripts/wxai/shared_cameras.py \
		--robot-name $(WXAI_ROBOT_NAME) \
		--cameras '$(WXAI_SHARED_CAMERAS)'

.PHONY: wxai-connect-left-leader
wxai-connect-left-leader: ## Wire wxai left leader -> left follower over P2P
	uv run python scripts/wxai/connect_leader.py \
		--leader-name $(WXAI_LEADER_NAME) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left

.PHONY: wxai-connect-right-leader
wxai-connect-right-leader: ## Wire wxai right leader -> right follower over P2P
	uv run python scripts/wxai/connect_leader.py \
		--leader-name $(WXAI_LEADER_NAME) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id right

.PHONY: wxai-connect-leaders
wxai-connect-leaders: ## Wire both leaders -> followers over P2P
	uv run python scripts/wxai/connect_leader.py \
		--leader-name $(WXAI_LEADER_NAME) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left right

WXAI_SHARED_CAMERA_NAMES ?=

.PHONY: wxai-connect-left-inference
wxai-connect-left-inference: ## Wire inference <-> wxai left arm over P2P
	uv run python scripts/wxai/connect_inference.py \
		--inference-name wxai_left_inference \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left \
		--cameras wrist \
		$(if $(WXAI_SHARED_CAMERA_NAMES),--shared-cameras $(WXAI_SHARED_CAMERA_NAMES))

.PHONY: wxai-connect-right-inference
wxai-connect-right-inference: ## Wire inference <-> wxai right arm over P2P
	uv run python scripts/wxai/connect_inference.py \
		--inference-name wxai_right_inference \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id right \
		--cameras wrist \
		$(if $(WXAI_SHARED_CAMERA_NAMES),--shared-cameras $(WXAI_SHARED_CAMERA_NAMES))

.PHONY: wxai-connect-bimanual-inference
wxai-connect-bimanual-inference: ## Wire inference <-> wxai both arms over P2P
	uv run python scripts/wxai/connect_inference.py \
		--inference-name wxai_bimanual_inference \
		--robot-name $(WXAI_ROBOT_NAME) \
		--arm-id left right \
		--cameras wrist \
		$(if $(WXAI_SHARED_CAMERA_NAMES),--shared-cameras $(WXAI_SHARED_CAMERA_NAMES))

.PHONY: wxai-teleop-bimanual
wxai-teleop-bimanual: ## Single-process bimanual wxai teleop
	uv run python scripts/wxai/teleop_bimanual.py \
		--left-follower-ip $(WXAI_LEFT_FOLLOWER_IP) \
		--right-follower-ip $(WXAI_RIGHT_FOLLOWER_IP) \
		--left-leader-ip $(WXAI_LEFT_LEADER_IP) \
		--right-leader-ip $(WXAI_RIGHT_LEADER_IP) \
		--robot-name $(WXAI_ROBOT_NAME) \
		--leader-name $(WXAI_LEADER_NAME) \
		--cameras '$(WXAI_LEFT_CAMERAS)' \
		$(if $(WXAI_SHARED_CAMERAS),--shared-cameras '$(WXAI_SHARED_CAMERAS)') \
		$(if $(WXAI_MAX_RELATIVE_TARGET),--max-relative-target $(WXAI_MAX_RELATIVE_TARGET))

# ─── WXAI (grouped) ─────────────────────────────────────────────────────────

define _run_group
	trap 'kill 0; wait' INT TERM; $(1) & $(2) & $(3) & wait
endef

.PHONY: wxai-followers
wxai-followers: ## Start both followers + shared cameras
	@trap 'kill 0; wait' INT TERM; \
	$(MAKE) wxai-left-follower & \
	$(MAKE) wxai-right-follower & \
	$(MAKE) wxai-shared-cameras & \
	wait

.PHONY: wxai-leaders
wxai-leaders: ## Start both leaders
	@trap 'kill 0; wait' INT TERM; \
	$(MAKE) wxai-left-leader & \
	$(MAKE) wxai-right-leader & \
	wait

.PHONY: wxai-all
wxai-all: ## Start both followers, shared cameras, and both leaders
	@trap 'kill 0; wait' INT TERM EXIT; \
	$(MAKE) wxai-left-follower & \
	$(MAKE) wxai-right-follower & \
	$(MAKE) wxai-shared-cameras & \
	$(MAKE) wxai-left-leader & \
	$(MAKE) wxai-right-leader & \
	wait

.PHONY: wxai-kill
wxai-kill: ## Kill all running wxai processes
	@pkill -f 'repoch-wxai-(follower|leader)' 2>/dev/null || true
	@pkill -f 'shared_cameras.py' 2>/dev/null || true
	@pkill -f 'repoch-inference.*wxai' 2>/dev/null || true
	@echo "All wxai processes killed."

# ─── Sim (MuJoCo) ──────────────────────────────────────────────────────

SIM_MUJOCO_ROBOT_NAME ?= mujoco_sim
SIM_MANISKILL_ROBOT_NAME ?= maniskill_sim
SIM_HZ ?= 30
SIM_DEMOS ?= 50
SIM_SERIES ?= joint_0,joint_1,joint_2,joint_3,joint_4,joint_5,joint_6,gripper
SIM_CAMERAS ?= {"camera_high": {}, "camera_wrist": {}}
# Camera render size — set to match the policy's expected image (W x H) so P2P
# channels connect without a dimension mismatch.
SIM_RENDER_WIDTH ?= 640
SIM_RENDER_HEIGHT ?= 480

.PHONY: mujoco-pick-cube
mujoco-pick-cube: ## Start MuJoCo pick-cube sim
	uv run --extra mujoco python scripts/sim_getting_started/mujoco_follower.py \
		--robot-name $(SIM_MUJOCO_ROBOT_NAME) \
		--hz $(SIM_HZ) \
		--render-width $(SIM_RENDER_WIDTH) \
		--render-height $(SIM_RENDER_HEIGHT)

.PHONY: mujoco-pick-cube-gui
mujoco-pick-cube-gui: ## Start MuJoCo pick-cube sim with 3D viewer
	uv run --extra mujoco python scripts/sim_getting_started/mujoco_follower.py \
		--robot-name $(SIM_MUJOCO_ROBOT_NAME) \
		--hz $(SIM_HZ) \
		--render-width $(SIM_RENDER_WIDTH) \
		--render-height $(SIM_RENDER_HEIGHT) \
		--gui

.PHONY: mujoco-pick-cube-collect
mujoco-pick-cube-collect: ## Collect pick-cube demos via motion planner (MuJoCo)
	uv run python scripts/sim_getting_started/motion_plan_controller.py \
		-n $(SIM_DEMOS) \
		--robot-name $(SIM_MUJOCO_ROBOT_NAME)

# ─── Sim (ManiSkill) ──────────────────────────────────────────────────

.PHONY: maniskill-pick-cube
maniskill-pick-cube: ## Start ManiSkill pick-cube sim
	uv run --extra maniskill python scripts/sim_getting_started/follower.py \
		--robot-name $(SIM_MANISKILL_ROBOT_NAME) \
		--hz $(SIM_HZ)

.PHONY: maniskill-pick-cube-collect
maniskill-pick-cube-collect: ## Collect pick-cube demos via motion planner (ManiSkill)
	uv run python scripts/sim_getting_started/motion_plan_controller.py \
		-n $(SIM_DEMOS) \
		--robot-name $(SIM_MANISKILL_ROBOT_NAME)

# ─── Model Inference ──────────────────────────────────────────────────

.PHONY: so101-inference
so101-inference: ## Run lerobot model inference for SO101
	uv run repoch-inference \
		--repoch-model-id $(SO101_REPOCH_MODEL_ID) \
		--name $(INFERENCE_NAME) \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(SO101_CAMERAS)' \
		$(if $(SO101_CAMERA_MAP),--camera-map '$(SO101_CAMERA_MAP)') \
		$(if $(SO101_SERIES),--series '$(SO101_SERIES)') \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: wxai-left-inference
wxai-left-inference: ## Run left-arm model inference
	uv run repoch-inference \
		--repoch-model-id $(WXAI_LEFT_MODEL_ID) \
		--name wxai_left_inference \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(WXAI_LEFT_CAMERAS_MAP)' \
		$(if $(WXAI_LEFT_CAMERA_MAP),--camera-map '$(WXAI_LEFT_CAMERA_MAP)') \
		$(if $(WXAI_SERIES),--series '$(WXAI_SERIES)') \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: wxai-right-inference
wxai-right-inference: ## Run right-arm model inference
	uv run repoch-inference \
		--repoch-model-id $(WXAI_RIGHT_MODEL_ID) \
		--name wxai_right_inference \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(WXAI_RIGHT_CAMERAS_MAP)' \
		$(if $(WXAI_RIGHT_CAMERA_MAP),--camera-map '$(WXAI_RIGHT_CAMERA_MAP)') \
		$(if $(WXAI_SERIES),--series '$(WXAI_SERIES)') \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: wxai-bimanual-inference
wxai-bimanual-inference: ## Run bimanual model inference
	uv run repoch-inference \
		--repoch-model-id $(WXAI_BIMANUAL_MODEL_ID) \
		--name wxai_bimanual_inference \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(WXAI_BIMANUAL_CAMERAS_MAP)' \
		$(if $(WXAI_BIMANUAL_CAMERA_MAP),--camera-map '$(WXAI_BIMANUAL_CAMERA_MAP)') \
		$(if $(WXAI_SERIES),--series '$(WXAI_SERIES)') \
		--arm-id left right \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: dk1-inference
dk1-inference: ## Run lerobot model inference for DK1
	uv run repoch-inference \
		--repoch-model-id $(DK1_REPOCH_MODEL_ID) \
		--name dk1_inference \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(DK1_CAMERAS)' \
		$(if $(DK1_CAMERA_MAP),--camera-map '$(DK1_CAMERA_MAP)') \
		$(if $(DK1_SERIES),--series '$(DK1_SERIES)') \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: mujoco-inference
mujoco-inference: ## Run inference on MuJoCo sim robot
	uv run repoch-inference \
		--repoch-model-id $(SIM_MUJOCO_MODEL_ID) \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(SIM_CAMERAS)' \
		--series '$(SIM_SERIES)' \
		--camera-width $(SIM_RENDER_WIDTH) \
		--camera-height $(SIM_RENDER_HEIGHT) \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

.PHONY: maniskill-inference
maniskill-inference: ## Run inference on ManiSkill sim robot
	uv run repoch-inference \
		--repoch-model-id $(SIM_MANISKILL_MODEL_ID) \
		--device $(INFERENCE_DEVICE) \
		--cameras '$(SIM_CAMERAS)' \
		--series '$(SIM_SERIES)' \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

# ─── Modal (cloud) ─────────────────────────────────────────────────────────

.PHONY: modal-inference
modal-inference: ## Run lerobot inference on Modal (joins headnet via Headscale)
	MODAL_GPU=$(MODAL_GPU) uv run modal run scripts/modal/inference.py \
		--repoch-model-id $(MODAL_REPOCH_MODEL_ID) \
		--name $(MODAL_INFERENCE_NAME) \
		--cameras '$(MODAL_CAMERAS)' \
		$(if $(MODAL_SERIES),--series '$(MODAL_SERIES)') \
		$(if $(MODAL_CAMERA_MAP),--camera-map '$(MODAL_CAMERA_MAP)') \
		$(if $(MODAL_ARM_ID),--arm-id "$(MODAL_ARM_ID)") \
		$(if $(CHUNK_SIZE),--chunk-size $(CHUNK_SIZE)) \
		$(if $(TEMPORAL_ENSEMBLE_COEFF),--temporal-ensemble-coeff $(TEMPORAL_ENSEMBLE_COEFF))

MODAL_REPLAY_NAME ?= modal_replay

.PHONY: modal-so101-replay
modal-so101-replay: ## Replay a recorded SO101 actions stream from Modal
	uv run modal run scripts/modal/replay.py \
		--session-id $(SO101_REPLAY_SESSION_ID) \
		--name $(MODAL_REPLAY_NAME)

# ─── Training ──────────────────────────────────────────────────────────────

.PHONY: train
train: ## Train a policy (configure via Makefile.local)
	uv run repoch-train \
		--repoch_dataset_id=$(TRAIN_DATASET_ID) \
		--policy.type=$(TRAIN_POLICY_TYPE) \
		--batch_size=$(TRAIN_BATCH_SIZE) \
		--steps=$(TRAIN_STEPS) \
		--log_freq=$(TRAIN_LOG_FREQ) \
		--save_freq=$(TRAIN_SAVE_FREQ) \
		--upload_to_repoch=$(TRAIN_PUSH_TO_REPOCH) \
		--repoch_model_name=$(TRAIN_MODEL_NAME) \
		--video_backend=pyav

.PHONY: resume-train
resume-train: ## Resume training from a Repoch checkpoint
	uv run repoch-train \
		--repoch_model_id=$(TRAIN_RESUME_MODEL_ID) \
		--resume=true \
		--steps=$(TRAIN_STEPS)

# ─── Streaming-dataloader training (train a LeRobot policy from a saved recipe) ──────
# Trains directly on the synchronised-segment cache via a recipe (its labels + fps +
# schema_mapping) — no dataset generation. Shares the TRAIN_* knobs with `train`;
# LeRobot policies expect the recipe's features named observation.state / action /
# observation.images.<cam>. STREAM_PROGRESSIVE=true starts training from the first ready
# segment and streams the rest in the background.
STREAM_RECIPE_ID ?=
STREAM_PROGRESSIVE ?= false

.PHONY: stream-train
stream-train: ## Train a LeRobot policy from a saved recipe (set STREAM_RECIPE_ID=<recipe_id>)
	uv run repoch-stream-lerobot-train \
		--recipe_id=$(STREAM_RECIPE_ID) \
		--policy.type=$(TRAIN_POLICY_TYPE) \
		--batch_size=$(TRAIN_BATCH_SIZE) \
		--steps=$(TRAIN_STEPS) \
		--log_freq=$(TRAIN_LOG_FREQ) \
		--save_freq=$(TRAIN_SAVE_FREQ) \
		--upload_to_repoch=$(TRAIN_PUSH_TO_REPOCH) \
		--repoch_model_name=$(TRAIN_MODEL_NAME) \
		--progressive=$(STREAM_PROGRESSIVE)
