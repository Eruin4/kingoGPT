"""Immutable selectors for the native website's model_config contract."""

from dataclasses import dataclass
import json
import os


@dataclass(frozen=True)
class NativeModelConfig:
    provider: str = "azure"
    model_name: str = "gpt-6.1-sol"
    deployment_name: str = "gpt-6.1-sol"

    def __post_init__(self):
        for value in (self.provider, self.model_name, self.deployment_name):
            if (not isinstance(value, str) or not value or len(value) > 200
                    or value != value.strip() or not value.isprintable()):
                raise ValueError("Native model selectors must be nonempty printable strings of at most 200 characters")

    def as_dict(self):
        # A fresh payload per request; callers cannot mutate another provider.
        return {"provider": self.provider, "model_name": self.model_name,
                "deployment_name": self.deployment_name}

    @classmethod
    def from_json(cls, value):
        message = "KINGOGPT_NATIVE_MODEL_CONFIG must be a JSON object with provider, model_name, and deployment_name strings"
        if not isinstance(value, str) or len(value) > 4096:
            raise ValueError(message)

        def unique_object(pairs):
            result = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError(message)
                result[key] = item
            return result

        try:
            config = json.loads(value, object_pairs_hook=unique_object)
            if not isinstance(config, dict) or set(config) != {"provider", "model_name", "deployment_name"}:
                raise ValueError(message)
            return cls(**config)
        except (ValueError, TypeError, RecursionError):
            # Do not include environment contents in startup errors.
            raise ValueError(message) from None


DEFAULT_NATIVE_MODEL = NativeModelConfig()
NATIVE_REASONING_EFFORTS = ("low", "medium", "high")


def native_model_from_env() -> NativeModelConfig:
    value = os.getenv("KINGOGPT_NATIVE_MODEL_CONFIG")
    return DEFAULT_NATIVE_MODEL if value is None else NativeModelConfig.from_json(value)


# Preserve explicitly configured GPT-5.2 installations after the default upgrade.
LEGACY_NATIVE_MODEL = NativeModelConfig("azure", "gpt-5.2", "gpt-5.2-gs-2025-12-11")
TERRA_NATIVE_MODEL = NativeModelConfig("azure", "gpt-6.1-terra", "gpt-6.1-terra")
NATIVE_REASONING_MODELS = frozenset((DEFAULT_NATIVE_MODEL, TERRA_NATIVE_MODEL))
# Legacy chat media and hosted inspection are separate native routes.
MEDIA_NATIVE_MODELS = frozenset((DEFAULT_NATIVE_MODEL, LEGACY_NATIVE_MODEL))
HOSTED_MEDIA_NATIVE_MODELS = MEDIA_NATIVE_MODELS | {TERRA_NATIVE_MODEL}


def supports_native_reasoning(model: NativeModelConfig, route: str, *, has_media: bool = False) -> bool:
    supported_route = route in ('playground', 'playground_vision') or (route == 'chat' and not has_media)
    return supported_route and model in NATIVE_REASONING_MODELS


def validate_native_reasoning_effort(model: NativeModelConfig, effort: str | None) -> None:
    if effort is None:
        return
    if effort not in NATIVE_REASONING_EFFORTS:
        raise ValueError("Reasoning effort must be low, medium, or high.")
    if model not in NATIVE_REASONING_MODELS:
        raise ValueError("Reasoning effort requires the GPT-6.1 Sol or Terra selector.")
