
from dotenv import load_dotenv

load_dotenv()

import ollama

client = ollama.Client(
    host="http://localhost:11434"
)

KNOWLEDGE_BASE = """

E-commerce Customer Support Policies:

1. Customers can return products within 7 days
   of receiving them.

2. Products must be unused and in their
   original packaging.

3. Refunds are processed within 5-7 business
   days after the returned product is approved.

4. Standard delivery takes 3-5 business days.

5. Cash on Delivery and credit card payments
   are accepted.

6. Orders can only be cancelled before
   they are shipped.
"""



def chatbot(user_question):

    prompt = f"""
    You are an e-commerce customer support assistant.

    Answer the customer's question using ONLY
    the following company policies.

    If the information is not available,
    clearly say that you don't know.

    Company policies:
    {KNOWLEDGE_BASE}

    Customer question:
    {user_question}
    """

    response = client.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    answer = response.message.content

    return answer
if __name__ == "__main__":

    question = "How long does a refund take?"

    print("Question:", question)
    print("Answer:", chatbot(question))