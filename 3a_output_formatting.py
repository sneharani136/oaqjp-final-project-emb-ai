"""
Module for detecting emotions in text using the IBM Watson NLP API.
"""
import json
import requests

def emotion_detector(text_to_analyse):
    """
    Sends text to the Watson NLP Emotion Predict API and extracts the
    emotion scores and the dominant emotion.
    
    Args:
        text_to_analyse (str): The text to be analyzed.
        
    Returns:
        dict: A dictionary containing the scores for anger, disgust, fear,
              joy, sadness, and the dominant emotion.
    """
    url = (
        'https://sn-watson-emotion.labs.skills.network/v1/'
        'watson.runtime.nlp.v1/NlpService/EmotionPredict'
    )
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    input_json = { "raw_document": { "text": text_to_analyse } }

    try:
        response = requests.post(url, json=input_json, headers=headers, timeout=5)
    except requests.exceptions.RequestException:
        # Mock endpoint is down or timed out.
        if not text_to_analyse:
            return {
                'anger': None, 'disgust': None, 'fear': None,
                'joy': None, 'sadness': None, 'dominant_emotion': None
            }
        # If there is a connection error or timeout, return None values as a safe fallback
        return {
            'anger': None, 'disgust': None, 'fear': None,
            'joy': None, 'sadness': None, 'dominant_emotion': None
        }

    if response.status_code == 200:
        formatted_response = json.loads(response.text)
        emotions = formatted_response['emotionPredictions'][0]['emotion']

        anger_score = emotions['anger']
        disgust_score = emotions['disgust']
        fear_score = emotions['fear']
        joy_score = emotions['joy']
        sadness_score = emotions['sadness']

        emotion_list = {
            'anger': anger_score,
            'disgust': disgust_score,
            'fear': fear_score,
            'joy': joy_score,
            'sadness': sadness_score
        }

        dominant_emotion = max(emotion_list, key=emotion_list.get)

        return {
            'anger': anger_score,
            'disgust': disgust_score,
            'fear': fear_score,
            'joy': joy_score,
            'sadness': sadness_score,
            'dominant_emotion': dominant_emotion
        }

    return {
        'anger': None,
        'disgust': None,
        'fear': None,
        'joy': None,
        'sadness': None,
        'dominant_emotion': None
    }
