import requests
from config import HF_API_KEY_ANYA

def classify_text(text):
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    api_url = f"https://router.huggingface.co/hf-inference/models/{model_name}"

    headers = {"Authorization": f"Bearer {HF_API_KEY_ANYA}",
"Content-Type": "application/json"}
    payload = {"inputs": text}
    response=requests.post(api_url,headers=headers,json=payload)
    if response.status_code==200:
        try:
            result=response.json()[0]
            return[
                {"label": item["label"],"score":round(item["score"],3)}
                for item in result
            ]
        except Exception as e:
            return{"error":"Unexpected response format","details":response.json()}
    else:
        return f"Error:{response.status_code} - {response.text}"
if __name__=="__main__":
    sample_text="I am very sad today"
    result=classify_text(sample_text)
    print(result)

