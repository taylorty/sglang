import math
from types import SimpleNamespace
from unittest.mock import patch

from sglang.lang.backend.runtime_endpoint import (
    RuntimeEndpoint,
    compute_normalized_prompt_logprobs,
)
from sglang.lang.choices import token_length_normalized
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestNormalizedPromptLogprobs(CustomTestCase):
    def test_zero_logprob_is_included_in_average(self):
        input_logprobs = [
            (None, 0, "prefix"),
            (0.0, 1, "certain"),
            (-2.0, 2, "unlikely"),
        ]

        self.assertEqual(compute_normalized_prompt_logprobs(input_logprobs), -1.0)

    def test_missing_logprobs_score_as_negative_infinity(self):
        for input_logprobs in ([], [(None, 0, "prefix")]):
            with self.subTest(input_logprobs=input_logprobs):
                score = compute_normalized_prompt_logprobs(input_logprobs)
                self.assertTrue(math.isinf(score))
                self.assertLess(score, 0)

    def test_select_handles_empty_and_single_healed_token_logprobs(self):
        endpoint = RuntimeEndpoint.__new__(RuntimeEndpoint)
        stream = SimpleNamespace(text_="prefix")

        for input_logprobs in ([], [(0.0, 1, "prefix")]):
            with self.subTest(input_logprobs=input_logprobs):
                responses = [
                    {"meta_info": {"prompt_tokens": 1}},
                    [
                        {
                            "meta_info": {
                                "input_token_logprobs": input_logprobs,
                                "output_token_logprobs": [],
                            }
                        }
                    ],
                ]
                with patch.object(
                    endpoint, "_generate_http_request", side_effect=responses
                ):
                    decision = endpoint.select(
                        stream,
                        choices=["choice"],
                        temperature=0,
                        choices_method=token_length_normalized,
                    )

                self.assertEqual(decision.decision, "choice")
                self.assertEqual(decision.meta_info["input_token_logprobs"], [[]])
                score = decision.meta_info["normalized_prompt_logprobs"][0]
                self.assertTrue(math.isinf(score))
                self.assertLess(score, 0)


if __name__ == "__main__":
    import unittest

    unittest.main()
