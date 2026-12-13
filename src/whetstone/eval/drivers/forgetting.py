"""Local-only lm-eval hooks. No external judge or automatic dataset download."""


def instructions(doc, text):
    from lm_eval.tasks.ifeval.utils import process_results

    return process_results(doc, [text])


def mmlu_prompt(doc, examples):
    from lm_eval.tasks.mmlu_pro.utils import format_cot_example

    return "".join(format_cot_example(item) for item in examples) + format_cot_example(doc, including_answer=False)


def likelihoods(model, prompt, choices):
    from lm_eval.api.instance import Instance

    requests = [Instance(request_type="loglikelihood", doc={}, arguments=(prompt, choice), idx=i)
                for i, choice in enumerate(choices)]
    return [float(score) for score, _ in model.loglikelihood(requests)]
