from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    default_runtime_device,
)

from .config import Settings

logger = logging.getLogger(__name__)


class RuntimeLoadTimeoutError(RuntimeError):
    pass


class RuntimeManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._runtime: InferenceRuntime | None = None
        self._checkpoint_path: str | None = None

    def get(self) -> InferenceRuntime:
        if self._runtime is not None:
            return self._runtime

        timeout = float(self.settings.model_load_timeout)
        acquired = self._lock.acquire(timeout=max(timeout, 0.0))
        if not acquired:
            raise RuntimeLoadTimeoutError(
                f"Model is still loading. Retry after a moment. timeout={timeout:.1f}s"
            )

        try:
            if self._runtime is None:
                logger.info("loading runtime")
                t0 = time.perf_counter()

                # Lite モードが有効な場合、パッチを適用
                if self.settings.lite:
                    try:
                        import irodori_tts_lite
                        logger.info("Applying Irodori-TTS-Lite patch...")

                        # duration_donor が未指定の場合、自動的に v3 モデルから移植する
                        duration_donor_path = self.settings.lite_duration_donor
                        if duration_donor_path is None or str(duration_donor_path).strip() == "":
                            v3_repo = str(self.settings.hf_checkpoint).strip()
                            logger.info("No duration_donor specified. Downloading default v3 donor from hf://%s/model.safetensors", v3_repo)
                            duration_donor_path = hf_hub_download(repo_id=v3_repo, filename="model.safetensors")

                        logger.info("Using duration_donor: %s", duration_donor_path)

                        irodori_tts_lite.configure(
                            use_fused=bool(self.settings.lite_use_fused),
                            force_fp16=bool(self.settings.lite_force_fp16),
                            duration_donor=duration_donor_path,
                            codec_int4=bool(self.settings.lite_codec_int4),
                            codec_int4_groupsize=int(self.settings.lite_codec_int4_groupsize),
                        )
                        irodori_tts_lite.patch()
                        logger.info("Irodori-TTS-Lite patch applied successfully.")
                    except ImportError as e:
                        logger.error(
                            "irodori-tts-lite is not installed. "
                            "Please install it using: pip install git+https://github.com/kizuna-intelligence/Irodori-TTS-Lite.git"
                        )
                        raise ImportError("irodori-tts-lite package not found.") from e

                self._checkpoint_path = self._resolve_checkpoint_path()
                logger.info("checkpoint resolved: %s", self._checkpoint_path)

                # コーデックリポジトリの解決 (通常通り設定のレポジトリを使用)
                codec_repo = str(self.settings.codec_repo)

                self._runtime = InferenceRuntime.from_key(
                    RuntimeKey(
                        checkpoint=self._checkpoint_path,
                        model_device=self._resolve_device(self.settings.model_device),
                        codec_repo=codec_repo,
                        model_precision=str(self.settings.model_precision),
                        codec_device=self._resolve_device(self.settings.codec_device),
                        codec_precision=str(self.settings.codec_precision),
                        codec_deterministic_encode=bool(self.settings.codec_deterministic_encode),
                        codec_deterministic_decode=bool(self.settings.codec_deterministic_decode),
                        compile_model=bool(self.settings.compile_model),
                        compile_dynamic=bool(self.settings.compile_dynamic),
                    )
                )
                elapsed = time.perf_counter() - t0
                logger.info("runtime loaded in %.2fs", elapsed)
            return self._runtime
        finally:
            self._lock.release()

    @property
    def checkpoint_path(self) -> str | None:
        return self._checkpoint_path

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    @property
    def is_loading(self) -> bool:
        return self._runtime is None and self._lock.locked()

    def _resolve_checkpoint_path(self) -> str:
        checkpoint_val = self.settings.checkpoint
        # Liteモードが有効で、かつ通常のチェックポイントが未指定の場合は、デフォルトのLiteチェックポイントを使用する
        if self.settings.lite and (checkpoint_val is None or str(checkpoint_val).strip() == ""):
            checkpoint_val = self.settings.lite_checkpoint

        if checkpoint_val is not None and str(checkpoint_val).strip() != "":
            # hf:// プレフィックスのパースと解決 (HuggingFace Hubからの自動ダウンロード)
            if str(checkpoint_val).startswith("hf://"):
                raw_path = str(checkpoint_val)[5:]  # "hf://" を取り除く
                parts = raw_path.split("/")
                if len(parts) >= 3:
                    # リポジトリIDとファイル名に分割する (例: org/repo/filename)
                    repo_id = "/".join(parts[:-1])
                    filename = parts[-1]
                    logger.info("downloading checkpoint from hf://%s/%s", repo_id, filename)
                    t0 = time.perf_counter()
                    # HuggingFace Hubからファイルをダウンロード（またはローカルキャッシュから取得）
                    path = hf_hub_download(repo_id=repo_id, filename=filename)
                    elapsed = time.perf_counter() - t0
                    logger.info("checkpoint download/cache lookup completed in %.2fs", elapsed)
                    return path
                else:
                    raise ValueError(f"Invalid hf:// path format: {checkpoint_val}. Expected hf://org/repo/filename")

            # ローカルファイルパスとして解決
            path = Path(str(checkpoint_val)).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            return str(path)

        repo_id = str(self.settings.hf_checkpoint).strip()
        if repo_id == "":
            raise ValueError("Set IRODORI_CHECKPOINT or IRODORI_HF_CHECKPOINT.")
        logger.info("downloading checkpoint from hf://%s/model.safetensors", repo_id)
        t0 = time.perf_counter()
        path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        elapsed = time.perf_counter() - t0
        logger.info("checkpoint download/cache lookup completed in %.2fs", elapsed)
        return path

    @staticmethod
    def _resolve_device(value: str) -> str:
        raw = str(value).strip().lower()
        if raw in {"", "auto"}:
            return default_runtime_device()
        return str(value)
