from dotenv import load_dotenv
import os

# Azure SDK imports
from azure.core.credentials import AzureKeyCredential
from azure.ai.formrecognizer import DocumentAnalysisClient


def main():

    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    try:
        # Load environment variables
        load_dotenv()
        endpoint = os.getenv('ENDPOINT')
        key = os.getenv('KEY')

        # Settings for the invoice example
        fileUri = (
            "https://github.com/MicrosoftLearning/mslearn-ai-information-extraction/"
            "blob/main/Labfiles/prebuilt-doc-intelligence/sample-invoice/sample-invoice.pdf?raw=true"
        )
        fileLocale = "en-US"
        fileModelId = "prebuilt-invoice"

        print(f"\nConnecting to Forms Recognizer at: {endpoint}")
        print(f"Analyzing invoice at: {fileUri}")

        # Create the client
        document_analysis_client = DocumentAnalysisClient(
            endpoint=endpoint, credential=AzureKeyCredential(key)
        )

        # Analyze the invoice from URL
        poller = document_analysis_client.begin_analyze_document_from_url(
            model_id=fileModelId,
            document_url=fileUri,
            locale=fileLocale
        )

        result = poller.result()

        # Display results
        for idx, receipt in enumerate(result.documents):

            vendor_name = receipt.fields.get("VendorName")
            if vendor_name:
                print(
                    f"\nVendor Name: {vendor_name.value} "
                    f"(Confidence: {vendor_name.confidence:.2f})"
                )

            customer_name = receipt.fields.get("CustomerName")
            if customer_name:
                print(
                    f"Customer Name: {customer_name.value} "
                    f"(Confidence: {customer_name.confidence:.2f})"
                )

            invoice_total = receipt.fields.get("InvoiceTotal")
            if invoice_total:
                print(
                    f"Invoice Total: {invoice_total.value.symbol}{invoice_total.value.amount} "
                    f"(Confidence: {invoice_total.confidence:.2f})"
                )

        print("\nAnalysis complete.\n")

    except Exception as ex:
        print(f"\nERROR: {ex}\n")


if __name__ == "__main__":
    main()

