"""Reward-model wrappers. The RM is the black box ARGO explains; it is frozen."""

from open_argo.reward_model.base import BaseRewardModel, RewardModel
from open_argo.reward_model.mock import MockRewardModel

__all__ = ["RewardModel", "BaseRewardModel", "MockRewardModel"]
