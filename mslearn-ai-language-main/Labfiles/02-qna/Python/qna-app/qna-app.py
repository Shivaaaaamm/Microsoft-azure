from dotenv import load_dotenv
import os

# import namespaces
from azure.core.credentials import AzureKeyCredential 
from azure.ai.language.questionanswering import QuestionAnsweringClient   


def main():
    try:
        # Get Configuration Settings
        load_dotenv()  # Load environment variables from .env file
        ai_endpoint = os.getenv('AI_SERVICE_ENDPOINT')  
        ai_key = os.getenv('AI_SERVICE_KEY')
        ai_project_name = os.getenv('QA_PROJECT_NAME')
        ai_deployment_name = os.getenv('QA_DEPLOYMENT_NAME')

        # Ensure the required environment variables are loaded
        if not ai_endpoint or not ai_key or not ai_project_name or not ai_deployment_name:
            raise ValueError("One or more environment variables are missing. Please check your .env file.")
        
        # Create client using endpoint and key
        credential = AzureKeyCredential(ai_key)
        ai_client = QuestionAnsweringClient(endpoint=ai_endpoint, credential=credential)

        print("You can now start asking questions! Type 'quit' to exit.")

        # Submit a question and display the answer
        while True:
            user_question = input('\nQuestion:\n')
            if user_question.lower() == "quit":                
                print("Exiting the application. Goodbye!")
                break

            # Get the answer from Azure QnA service
            response = ai_client.get_answers(
                question=user_question,
                project_name=ai_project_name,
                deployment_name=ai_deployment_name
            )

            if not response.answers:
                print("No answers found. Try asking something else.")
            else:
                for candidate in response.answers:
                    print(f"Answer: {candidate.answer}")
                    print(f"Confidence: {candidate.confidence:.2f}")
                    print(f"Source: {candidate.source}")
    
    except Exception as ex:
        print(f"An error occurred: {ex}")


if __name__ == "__main__":
    main()
