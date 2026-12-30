import unittest
from unittest.mock import Mock

from prepare_data import pack


class PackingTests(unittest.TestCase):
    def test_document_boundaries_and_limit(self):
        tokenizer = Mock()
        tokenizer.get_vocab_size.return_value = 128256
        tokenizer.token_to_id.side_effect = [128000, 128001]
        tokenizer.encode.return_value.ids = [42, 99]
        ids = pack(["one", " ", "two"], tokenizer, 6)
        self.assertEqual(ids.tolist(), [128000, 42, 99, 128001, 128000, 42])
        tokenizer.encode.assert_called_with("two", add_special_tokens=False)
