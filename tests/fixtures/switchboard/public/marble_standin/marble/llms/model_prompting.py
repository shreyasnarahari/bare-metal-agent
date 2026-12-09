"""Stand-in of MARBLE's model_prompting: the module attribute litellm.completion behind a catch-all retry."""

import time

import litellm


def api_calling_error_exponential_backoff(retries=5, base_wait_time=1):
    def decorator(func):
        def wrapper(*args, **kwargs):
            attempts = 0
            while attempts < retries:
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # upstream catches every Exception, sleeps, and finally returns None
                    print(f"Attempt {attempts + 1} failed: {exc}")
                    time.sleep(0)
                    attempts += 1
            return None

        return wrapper

    return decorator


@api_calling_error_exponential_backoff(retries=5, base_wait_time=1)
def model_prompting(llm_model, messages, return_num=1, max_token_num=512, temperature=0.0, top_p=None, stream=None,
                    mode=None, tools=None, tool_choice=None):
    completion = litellm.completion(model=llm_model, messages=messages, max_tokens=max_token_num, n=return_num,
                                    top_p=top_p, temperature=temperature, stream=stream, tools=tools,
                                    tool_choice=tool_choice, base_url=None)
    message = completion.choices[0].message
    assert message is not None
    return [message]
