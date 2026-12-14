The project uses deepeval and a RAG system for evaluation. Ollama is used to execute test cases and chat bot from both sides. Ollama version 3.2.1 is used. 

Project Architecture:

[ Python virtual environment .venv ] ----- [ Deepeval ] ----- (test_chatbot.py used for test cases)
       |                                        | 
       |                                        | (Same llama 3.2.1b model used for deepeval and chatbot)
      [ Ollama ]                                |
      [ llama 3.2.1b ]                 -----> app.py (chatbot)


Project goals
- Build a small customer-support chatbot that answers using a defined
  set of company policies.
- Run the chatbot locally with Ollama rather than relying on a paid
  hosted LLM API for answer generation.
- Create repeatable test cases with pytest.
- Evaluate answers with DeepEval.
- Learn to distinguish application defects from evaluation failures


Technology Stack:
1. Python 3.11                         Application and test code

2. Ollama                              Runs the local llama3.2:1b model

3. ollama Python package             Sends chat requests to the local
Ollama server

4. DeepEval                            Evaluates LLM outputs

5. pytest                              Discovers and runs the test cases
6. python-dotenv                       Loads environment variables from
   .env

How the project works
1. A customer question is passed to chatbot() in app.py.
2. The application adds the e-commerce policy text and instructions to
   the prompt.
3. Ollama runs llama3.2:1b and returns an answer.
4. test_chatbot.py calls the chatbot for each test question.
5. Each result is wrapped in a DeepEval LLMTestCase.
6. DeepEval evaluates the answer using the configured metrics and the
   expected answer/reference context.


   Customer question
       |
       v
app.py: chatbot()
       |
       +---- Policy knowledge text
       |
       v
Ollama: llama3.2:1b
       |
       v
Actual answer
       |
       v
test_chatbot.py / pytest
       |
       +---- Answer Relevancy
       +---- Faithfulness
       +---- G-Eval: Answer Correctness
       |
       v
Test results and metric scores

