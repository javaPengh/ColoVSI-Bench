import importlib
import os
import sys

import hf_transfer
from loguru import logger

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

logger.remove()
logger.add(sys.stdout, level="WARNING")

AVAILABLE_MODELS = {
    "colongpt": "ColonGPT",
    "gemini3_1_flash_lite": "Gemini3_1FlashLite",
    "gemini3_1_pro": "Gemini3_1Pro",
    "gemma_3_4b": "Gemma3_4B",
    "gemma_3_27b": "Gemma3_27B",
    "gemma_4_12b": "Gemma4_12B",
    "gemma_4_26b_a4b": "Gemma4_26B_A4B",
    "gemma_4_31b": "Gemma4_31B",
    "gpt5_4": "GPT5_4",
    "huatuogpt_vision_34b": "HuatuoGPTVision34B",
    "llava_onevision_1_5": "Llava_OneVision_1_5",
    "lingshu_7b": "Lingshu7B",
    "lingshu_32b": "Lingshu32B",
    "medgemma_4b": "MedGemma4B",
    "medgemma_27b": "MedGemma27B",
    "medmo_8b_next": "MedMO8BNext",
    "qwen2_5vl_7b": "Qwen2_5VL_7B",
    "qwen2_5vl_32b": "Qwen2_5VL_32B",
    "qwen2_5vl_72b_api": "Qwen2_5VL_72B_API",
    "qwen3vl": "Qwen3VL",
    "qwen3vl_2b": "Qwen3VL_2B",
    "qwen3vl_32b": "Qwen3VL_32B",
    "qwen3vl_235b_a22b_api": "Qwen3VL_235B_A22B_API",
    "internvl3_5": "InternVL3_5",
    "internvl3_5_30b_a3b": "InternVL3_5_30B_A3B",
    "qwen3_5_27b": "Qwen3_5_27B",
    "qwen3_5_35b_a3b": "Qwen3_5_35B_A3B",
    "internvideo2_5_chat_8b": "InternVideo2_5_Chat",
}


def get_model(model_name):
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model {model_name} not found in available models.")

    model_class = AVAILABLE_MODELS[model_name]
    try:
        module = __import__(f"lmms_eval.models.{model_name}", fromlist=[model_class])
        return getattr(module, model_class)
    except Exception as e:
        logger.error(f"Failed to import {model_class} from {model_name}: {e}")
        raise


if os.environ.get("LMMS_EVAL_PLUGINS", None):
    # Allow specifying other packages to import models from
    for plugin in os.environ["LMMS_EVAL_PLUGINS"].split(","):
        m = importlib.import_module(f"{plugin}.models")
        for model_name, model_class in getattr(m, "AVAILABLE_MODELS").items():
            try:
                exec(f"from {plugin}.models.{model_name} import {model_class}")
            except ImportError as e:
                logger.debug(f"Failed to import {model_class} from {model_name}: {e}")
