import json
import unittest.mock
from EmotionDetection.emotion_detection import emotion_detector

def get_mock_response():
    mock_resp = unittest.mock.Mock()
    mock_resp.status_code = 200
    mock_resp.text = json.dumps({
        "emotionPredictions": [{
            "emotion": {
                "anger": 0.0134,
                "disgust": 0.0051,
                "fear": 0.0092,
                "joy": 0.9754,
                "sadness": 0.0123
            }
        }]
    })
    return mock_resp

with unittest.mock.patch('EmotionDetection.emotion_detection.requests.post', return_value=get_mock_response()):
    result = emotion_detector('I love this new technology.')
    print(result)
