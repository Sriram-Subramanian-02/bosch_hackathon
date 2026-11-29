import unittest
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import patch

from model_api import Client, request as api_request
from settings import EMBED_DIMENSIONS, EMBED_DOCUMENT_MODEL, EMBED_QUERY_MODEL


class ModelAPITests(unittest.TestCase):
    def test_document_and_query_models_share_configured_dimensions(self):
        response = {"embeddings": {"float": [[0.0] * EMBED_DIMENSIONS]}}
        with patch('model_api.request', return_value=response) as request:
            client = Client('test-key')
            client.embed(texts=['manual'], input_type='search_document')
            payload = request.call_args.args[1]
            self.assertEqual(payload['model'], EMBED_DOCUMENT_MODEL)
            self.assertEqual(payload['output_dimension'], EMBED_DIMENSIONS)
            client.embed(texts=['question'])
            self.assertEqual(request.call_args.args[1]['model'], EMBED_QUERY_MODEL)

    def test_bad_shape_is_rejected_before_upload(self):
        with patch('model_api.request', return_value={"embeddings": {"float": [[0.0]]}}):
            with self.assertRaisesRegex(ValueError, 'embedding shape'):
                Client('test-key').embed(texts=['manual'])

    def test_chat_returns_text_only(self):
        response = {"message": {"content": [
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "Answer"},
        ]}}
        with patch('model_api.request', return_value=response) as request:
            result = Client('test-key').chat(message='question', model='command-a-plus-05-2026')
            self.assertEqual(result.text, 'Answer')
            self.assertEqual(request.call_args.args[1]['thinking'], {'type': 'enabled'})

    def test_monthly_quota_is_not_retried(self):
        error = HTTPError('https://api.cohere.com/v2/chat', 429, 'quota', {},
                          BytesIO(b'{"message":"limited to 1000 API calls / month"}'))
        with patch('model_api._pace_requests'), \
                patch('model_api.urllib.request.urlopen', side_effect=error) as send:
            with self.assertRaisesRegex(RuntimeError, 'monthly API quota exhausted'):
                api_request('chat', {}, 'test-key')
            self.assertEqual(send.call_count, 1)


if __name__ == '__main__':
    unittest.main()
