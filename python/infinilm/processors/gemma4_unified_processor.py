from pathlib import Path

from ..llm.static_scheduler import StaticSchedulerOutput
from ..multimodal.multimodal import resolve_multimodal_inputs
from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """Use the checkpoint's chat template and encoder-free media preprocessing."""

    def __init__(self, model_dir_path: str):
        from transformers import AutoConfig, AutoProcessor

        config = AutoConfig.from_pretrained(model_dir_path, local_files_only=True)
        self.position_count = config.vision_config.mm_posemb_size
        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer

    def load_audio(self, url):
        """Decode local audio before the HF processor splits it into waveform frames."""
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        path = Path(url)
        if path.suffix.lower() not in {".wav", ".mp3"} or not path.is_file():
            raise ValueError("Expected a local WAV or MP3 file.")
        try:
            samples, rate = sf.read(path, dtype="float32", always_2d=True)
        except sf.LibsndfileError as exc:
            raise ValueError("Cannot decode audio file.") from exc
        if not samples.size or rate <= 0 or not np.isfinite(samples).all():
            raise ValueError("Invalid or empty audio.")
        return resample_poly(
            samples.mean(axis=1), self.processor.feature_extractor.sampling_rate, rate
        )

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        messages = []
        has_media = False
        for message in conversation:
            content = message.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if not isinstance(content, list):
                raise ValueError("Expected text or a list of chat content items.")
            parts = []
            for item in content:
                kind = item.get("type") if isinstance(item, dict) else None
                if kind == "text" and isinstance(item.get("text"), str):
                    parts.append(item)
                elif kind in ("image_url", "audio_url"):
                    source = item.get(kind)
                    if (
                        not isinstance(source, dict)
                        or not isinstance(source.get("url"), str)
                        or not source["url"]
                    ):
                        raise ValueError(f"Missing {kind} URL.")
                    parts.append({"type": kind.removesuffix("_url")})
                    has_media = True
                else:
                    raise ValueError(f"Unsupported Gemma 4 Unified content: {kind}.")
            messages.append({**message, "content": parts})

        # Direct inference and the HTTP service must expand the same placeholders.
        if has_media and tokenize:
            return_dict = kwargs.pop("return_dict", True)
            tensors = kwargs.pop("return_tensors", "pt")
            rendered = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
                **kwargs,
            )
            media = resolve_multimodal_inputs(
                conversation, audio_loader=self.load_audio
            )
            batch = self(
                rendered,
                images=media["images"],
                audios=media["audios"],
                return_tensors=tensors,
            )
            return batch if return_dict else batch["input_ids"]
        return self.processor.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    def encode_chat_inputs(self, conversation, **kwargs):
        return self.apply_chat_template(
            conversation, tokenize=True, return_dict=True, **kwargs
        )

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors=None,
        **kwargs,
    ):
        if videos:
            raise ValueError("Gemma 4 Unified video input is unsupported.")
        if prompt.count(self.processor.image_token) != len(
            images or []
        ) or prompt.count(self.processor.audio_token) != len(audios or []):
            raise ValueError("Media placeholder count does not match inputs.")
        if not images and not audios:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)
        return self.processor(
            text=[prompt],
            images=images or None,
            audio=audios or None,
            add_special_tokens=False,
            return_tensors=return_tensors or "pt",
            **kwargs,
        )

    @staticmethod
    def _ranges(ids, marker):
        """One half-open span per image or waveform, excluding boundary tokens."""
        ranges = []
        for index, token in enumerate(ids):
            if token == marker:
                if ranges and ranges[-1][1] == index:
                    ranges[-1][1] += 1
                else:
                    ranges.append([index, index + 1])
        return ranges

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        mappings = []
        for token, identifiers in (
            (self.processor.image_token_id, image_ids or []),
            (self.processor.audio_token_id, audio_ids or []),
        ):
            ranges = self._ranges(prompt_token_ids, token)
            if len(ranges) != len(identifiers):
                raise ValueError("Media token spans do not match input count.")
            for (start, _), identifier in zip(ranges, identifiers):
                mappings.append({"start_index": start, "identifier": identifier})
        return sorted(mappings, key=lambda item: item["start_index"])

    def media_inputs(self, encoded):
        """Pack only valid HF patches/frames for one unpadded prefill."""
        import torch

        from .. import _core as core

        ids = encoded["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1 or not encoded["attention_mask"].all():
            raise ValueError("Expected one unpadded Gemma 4 Unified request.")
        ids = ids[0].tolist()
        result = {}
        for token, name, metadata, target in (
            (
                self.processor.image_token_id,
                "pixel_values",
                "image_position_ids",
                "visual_token_ranges",
            ),
            (
                self.processor.audio_token_id,
                "input_features",
                "input_features_mask",
                "audio_token_ranges",
            ),
        ):
            ranges = self._ranges(ids, token)
            values, info = encoded.get(name, []), encoded.get(metadata, [])
            if len(ranges) != len(values) or len(values) != len(info):
                raise ValueError(f"{name} count does not match media token spans.")
            for (start, end), rows, layout in zip(ranges, values, info):
                if name == "pixel_values":
                    if (
                        layout.ndim != 2
                        or layout.size(-1) != 2
                        or layout.is_floating_point()
                    ):
                        raise ValueError("Expected integer (x, y) image coordinates.")
                    valid = ((layout >= 0) & (layout < self.position_count)).all(dim=-1)
                    if not (valid | (layout == -1).all(dim=-1)).all():
                        raise ValueError("Invalid image patch coordinates.")
                else:
                    valid = layout.bool()
                if valid.shape != rows.shape[:1] or int(valid.sum()) != end - start:
                    raise ValueError(f"{name} length does not match media token span.")
                if name == "pixel_values":
                    result.setdefault(metadata, []).append(
                        core.from_torch(layout[valid].to(torch.int64))
                    )
                result.setdefault(name, []).append(
                    core.from_torch(rows[valid].to(torch.bfloat16))
                )
                result.setdefault(target, []).extend([start, end])
        return result

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        inputs = super().build_model_inputs(scheduler_output, *args, **kwargs)
        if scheduler_output.is_prefill and any(
            request.has_multimodal_inputs
            for request in scheduler_output.scheduled_requests
        ):
            if (
                not isinstance(scheduler_output, StaticSchedulerOutput)
                or scheduler_output.num_requests != 1
                or scheduler_output.prefix_hit_len
            ):
                raise ValueError(
                    "Media require a complete single-request static prefill."
                )
            request = scheduler_output.scheduled_requests[0]
            inputs.update(self.media_inputs(request.processed_inputs))
        if (
            isinstance(scheduler_output, StaticSchedulerOutput)
            and scheduler_output.num_requests == 1
        ):
            request = scheduler_output.scheduled_requests[0]
            limit = request.sampling_params.max_tokens
            if request.has_multimodal_inputs and limit is not None:
                inputs["static_attention_length"] = request.get_prompt_length() + limit
        return inputs
