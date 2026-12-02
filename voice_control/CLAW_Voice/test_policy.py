import unittest
from voice import command_from_text, accepted

class PolicyTests(unittest.TestCase):
    def test_commands(self):
        for word in ('rest', 'open', 'close'):
            self.assertEqual(command_from_text('Jarvis ' + word), word)
    def test_no_wake_or_extra_words(self):
        for text in ('open', 'jarvis', 'jarvis do not open', 'jarvis open close', 'please jarvis open', 'jarvis closed', ''):
            self.assertIsNone(command_from_text(text))
    def test_verification_required_for_every_event(self):
        for score, confidence in ((.79, .99), (.99, .74), (float('nan'), .99)):
            self.assertFalse(accepted('open', score, .8, confidence, .75))
        self.assertFalse(accepted(None, .99, .8, .99, .75))
        self.assertTrue(accepted('rest', .85, .8, .9, .75))

if __name__ == '__main__':
    unittest.main()
