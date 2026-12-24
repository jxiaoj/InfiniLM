from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """Use the checkpoint's structured chat template for Unified text inputs."""

    def __init__(self, model_dir_path: str):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        messages = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if not isinstance(content, list) or any(
                not isinstance(part, dict)
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValueError(
                    "Gemma 4 Unified currently supports text messages only."
                )
            messages.append({**message, "content": content})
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
        if any(media is not None and len(media) for media in (images, videos, audios)):
            raise ValueError("Gemma 4 Unified media projections are not available.")
        return super().__call__(prompt, return_tensors=return_tensors, **kwargs)
