"""Unquantized Hugging Face CTC and Sunflower reference inference."""


class Transformers:
    def __init__(self, settings):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration

        self.settings = settings
        self.dtype = getattr(torch, settings["precision"])
        kwargs = {"revision": settings["revision"]}
        tokenizer_kwargs = {}
        if settings["backend"] == "sunflower":
            import json
            from pathlib import Path

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(settings["model"], "tokenizer_config.json", **kwargs)
            extras = json.loads(Path(path).read_text()).get("extra_special_tokens")
            if isinstance(extras, list):
                # The release uses a newer serialization. Preserve its existing tokens
                # using the equivalent Transformers 4.x additional-special-token field.
                tokenizer_kwargs = {"extra_special_tokens": {}, "additional_special_tokens": extras}
        self.processor = AutoProcessor.from_pretrained(
            settings["model"], **kwargs, **tokenizer_kwargs
        )
        model_type = (
            AutoModelForCTC if settings["backend"] == "ctc" else WhisperForConditionalGeneration
        )
        self.model = (
            model_type.from_pretrained(settings["model"], torch_dtype=self.dtype, **kwargs)
            .to("cuda")
            .eval()
        )

    def transcribe(self, rows, batch_size):
        import torch

        if self.settings["backend"] == "ctc":
            inputs = self.processor(
                [r["waveform"] for r in rows],
                sampling_rate=16000,
                padding=True,
                return_tensors="pt",
            )
            inputs = {
                k: v.to("cuda", dtype=self.dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                logits = self.model(**inputs).logits
            # Crop padded frames before CTC collapse; padding must not add words.
            lengths = self.model._get_feat_extract_output_lengths(inputs["attention_mask"].sum(-1))
            return [
                self.processor.decode(logits[i, : int(n)].argmax(-1)) for i, n in enumerate(lengths)
            ]
        # Sunbird's custom language tokens must replace the Whisper language mapping.
        hints = self.settings.get("language_tokens", {})
        language = rows[0]["language"]
        if any(r["language"] != language for r in rows):
            raise ValueError("Sunflower batches must contain one language")
        if language not in hints:
            raise ValueError(f"No verified Sunflower token for {language}; do not substitute Zulu")
        inputs = self.processor(
            [r["waveform"] for r in rows],
            sampling_rate=16000,
            do_normalize=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        features = inputs.input_features.to("cuda", dtype=self.dtype)
        prefix = [
            self.model.config.decoder_start_token_id,
            hints[language],
            self.processor.tokenizer.convert_tokens_to_ids("<|transcribe|>"),
            self.processor.tokenizer.convert_tokens_to_ids("<|notimestamps|>"),
        ]
        decoder_input_ids = torch.tensor([prefix] * len(rows), device="cuda")
        with torch.inference_mode():
            ids = self.model.generate(
                features,
                attention_mask=inputs.attention_mask.to("cuda"),
                decoder_input_ids=decoder_input_ids,
                forced_decoder_ids=None,
                max_new_tokens=444,
                num_beams=1,
                do_sample=False,
            )
        return self.processor.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
