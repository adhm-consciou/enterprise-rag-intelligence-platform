from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def create_llm():
    """
    Create an instruction-following FLAN-T5 model.
    """

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return tokenizer, model