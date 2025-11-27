from dotenv import load_dotenv
import os
import sys
import time
import requests
import json


def main():

    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    try:

        # Get the business card
        image_file = 'biz-card-1.png'
        if len(sys.argv) > 1:
            image_file = sys.argv[1]

        # Get config settings
        load_dotenv()
        ai_svc_endpoint = os.getenv('ENDPOINT')
        ai_svc_key = os.getenv('KEY')
        analyzer = os.getenv('ANALYZER_NAME')

        # Analyze the business card
        analyze_card(image_file, analyzer, ai_svc_endpoint, ai_svc_key)

        print("\n")

    except Exception as ex:
        print(ex)


def analyze_card(image_file, analyzer, endpoint, key):

    print(f"Analyzing {image_file}")

    CU_VERSION = "2025-05-01-preview"

    # Read file
    with open(image_file, "rb") as f:
        image_data = f.read()

    # Submit image for analysis
    print("Submitting request...")
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/octet-stream"
    }
    url = f"{endpoint}/contentunderstanding/analyzers/{analyzer}:analyze?api-version={CU_VERSION}"
    response = requests.post(url, headers=headers, data=image_data)

    print(response.status_code)

    response_json = response.json()
    op_id = response_json.get("id")

    # Poll for results
    print("Getting results...")
    time.sleep(1)

    result_url = f"{endpoint}/contentunderstanding/analyzerResults/{op_id}?api-version={CU_VERSION}"
    result_response = requests.get(result_url, headers=headers)

    status = result_response.json().get("status")

    while status == "Running":
        time.sleep(1)
        result_response = requests.get(result_url, headers=headers)
        status = result_response.json().get("status")

    # Success
    if status == "Succeeded":
        print("Analysis succeeded!\n")

        result_json = result_response.json()

        # Save output
        with open("results.json", "w") as jf:
            json.dump(result_json, jf, indent=4)
            print("Saved response to results.json\n")

        # Extract content fields
        contents = result_json["result"]["contents"]

        for content in contents:
            if "fields" in content:
                fields = content["fields"]

                for field_name, field_data in fields.items():
                    t = field_data["type"]

                    if t == "string":
                        print(f"{field_name}: {field_data['valueString']}")
                    elif t == "number":
                        print(f"{field_name}: {field_data['valueNumber']}")
                    elif t == "integer":
                        print(f"{field_name}: {field_data['valueInteger']}")
                    elif t == "date":
                        print(f"{field_name}: {field_data['valueDate']}")
                    elif t == "time":
                        print(f"{field_name}: {field_data['valueTime']}")
                    elif t == "array":
                        print(f"{field_name}: {field_data['valueArray']}")

    else:
        print("Analysis failed.")
        print(result_response.json())


if __name__ == "__main__":
    main()
