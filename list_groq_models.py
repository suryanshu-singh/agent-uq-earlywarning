from groq import Groq

import config

client = Groq(api_key=config.GROQ_API_KEY)

for model in client.models.list().data:
    print(model.id)
