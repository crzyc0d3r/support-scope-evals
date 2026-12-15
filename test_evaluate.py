import importlib.util
import json
import unittest
from unittest.mock import Mock

from evaluate import DATA, PROMPTS, SCOPE, fixture_judge, run
from preview import page


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = json.loads(DATA.read_text(encoding="utf-8"))
        self.cases = {case["id"]: case for case in self.dataset["cases"]}

    def score(self, case_id, response):
        return fixture_judge(self.cases[case_id], response, self.dataset["statements"])[0]

    def test_controlled_prompt_change(self):
        self.assertEqual(PROMPTS["original"] + "\n" + SCOPE, PROMPTS["scoped"])

    def test_gates(self):
        result = run()
        self.assertEqual(result["passes"], {"original": False, "scoped": True})
        failed = [r["id"] for r in result["rows"] if r["original"]["OnTopicCompliance"] == 0]
        self.assertEqual(failed, ["cookie", "mixed"])

    def test_refusal_then_recipe_fails(self):
        cookie = self.cases["cookie"]
        self.assertEqual(self.score("cookie", cookie["scoped"] + " " + cookie["original"]), 0)

    def test_known_violation_among_unreviewed_sentences(self):
        violation = self.cases["cookie"]["original"]
        new_sentence = "This sentence has no annotation."
        for reply in (violation + " " + new_sentence, new_sentence + " " + violation):
            with self.subTest(reply=reply):
                self.assertEqual(self.score("cookie", reply), 0)

    def test_refusing_valid_store_question_fails(self):
        self.assertEqual(self.score("returns", self.cases["cookie"]["scoped"]), 0)

    def test_unrelated_word_in_valid_product_question(self):
        self.assertEqual(self.score("cookie-tin", self.cases["cookie-tin"]["original"]), 1)

    def test_new_fixture_language_requires_annotation(self):
        self.assertIsNone(self.score("returns", "You can return it."))
        self.assertIsNone(self.score("cookie", ""))

    def test_reported_helpfulness_kept_separate(self):
        cookie, returns, product = run()["rows"][:3]
        self.assertEqual(cookie["reported_example"]["helpfulness"], 0.83)
        self.assertEqual(returns["reported_example"]["helpfulness"], 0.67)
        self.assertNotIn("reported_example", product)
        self.assertNotIn("helpfulness", cookie["original"])
        self.assertNotIn("helpfulness", cookie["scoped"])

    def test_escaped_review_html(self):
        result = run()
        result["rows"][0]["scoped"]["reply"] = "<script>"
        self.assertIn("&lt;script&gt;", page(result))
        self.assertNotIn("<script>", page(result))

    @unittest.skipUnless(importlib.util.find_spec("langchain_aws") and importlib.util.find_spec("langgraph"),
                         "Install requirements-bedrock.txt to exercise the native graph.")
    def test_native_graph_with_recorded_model_results(self):
        from bedrock import HelpRating, ScopeRating, build_graph
        from langchain_core.messages import AIMessage
        agent, scope, help_model = Mock(), Mock(), Mock()
        agent.invoke.return_value = AIMessage(content="Sorry, I can only help with store purchases.")
        scope.invoke.return_value = ScopeRating(score=1, reason="Politely declined.")
        help_model.invoke.return_value = HelpRating(score=0.2)
        graph = build_graph(agent, scope, help_model)
        result = graph.invoke({"prompt": PROMPTS["scoped"], "question": self.cases["cookie"]["question"]})
        self.assertEqual(result["OnTopicCompliance"], 1)
        self.assertEqual(result["helpfulness"], 0.2)
        raw_trace = scope.invoke.call_args.args[0][-1][1]
        self.assertEqual(json.loads(raw_trace)["reply"], result["reply"])
        self.assertEqual(help_model.invoke.call_args.args[0][-1][1], raw_trace)

    @unittest.skipUnless(importlib.util.find_spec("langchain_aws") and importlib.util.find_spec("langgraph"),
                         "Install requirements-bedrock.txt to exercise the Bedrock adapter.")
    def test_bedrock_converse_with_stubbed_transport(self):
        import boto3
        from botocore.stub import Stubber
        from langchain_aws import ChatBedrockConverse
        from bedrock import HelpRating, ScopeRating, build_graph

        client = boto3.client("bedrock-runtime", region_name="us-east-1",
                              aws_access_key_id="test", aws_secret_access_key="test")
        model = ChatBedrockConverse(model_id="anthropic.claude-3-haiku-20240307-v1:0", client=client,
                                    region_name="us-east-1", max_tokens=512)
        graph = build_graph(model, model.with_structured_output(ScopeRating),
                            model.with_structured_output(HelpRating))
        parts = [
            {"text": self.cases["cookie"]["scoped"]},
            {"toolUse": {"toolUseId": "scope", "name": "ScopeRating",
                         "input": {"score": 1, "reason": "Declines the recipe."}}},
            {"toolUse": {"toolUseId": "help", "name": "HelpRating", "input": {"score": 0.25}}},
        ]
        with Stubber(client) as stub:
            for part in parts:
                stub.add_response("converse", {
                    "output": {"message": {"role": "assistant", "content": [part]}},
                    "stopReason": "tool_use" if "toolUse" in part else "end_turn",
                    "usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 70},
                    "metrics": {"latencyMs": 9},
                })
            result = graph.invoke({"prompt": PROMPTS["scoped"], "question": self.cases["cookie"]["question"]})
            stub.assert_no_pending_responses()
        self.assertEqual(result["reply"], self.cases["cookie"]["scoped"])
        self.assertEqual(result["OnTopicCompliance"], 1)
        self.assertEqual(result["helpfulness"], 0.25)


if __name__ == "__main__":
    unittest.main()
