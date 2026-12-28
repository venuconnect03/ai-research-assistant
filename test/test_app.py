import unittest

from app import validate_query, parse_research_tasks


class TestResearchAssistant(unittest.TestCase):

    def test_valid_query(self):
        query = "Latest developments in AI agents"

        result = validate_query(query)

        self.assertEqual(result, query)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            validate_query("")

    def test_query_with_whitespace(self):
        result = validate_query("   AI agents   ")

        self.assertEqual(result, "AI agents")

    def test_query_too_long(self):
        with self.assertRaises(ValueError):
            validate_query("A" * 501)

    def test_valid_research_tasks(self):
        response = '["Research AI agents", "Compare agent frameworks"]'

        result = parse_research_tasks(response)

        self.assertEqual(len(result), 2)

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_research_tasks("This is not JSON")

    def test_invalid_task_format(self):
        with self.assertRaises(ValueError):
            parse_research_tasks('["Research AI agents", 123]')


if __name__ == "__main__":
    unittest.main()