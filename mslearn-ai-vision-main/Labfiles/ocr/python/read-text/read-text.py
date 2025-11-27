from dotenv import load_dotenv
import os
import sys
from PIL import Image, ImageDraw
from matplotlib import pyplot as plt

# Azure Vision SDK
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential


def main():

    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    try:
        # Load configuration settings
        load_dotenv()
        ai_endpoint = os.getenv('AI_SERVICE_ENDPOINT')
        ai_key = os.getenv('AI_SERVICE_KEY')

        if not ai_endpoint or not ai_key:
            raise Exception("❌ Missing AI_SERVICE_ENDPOINT or AI_SERVICE_KEY in .env")

        # Get image path
        image_file = 'images/Business-card.jpg'
        if len(sys.argv) > 1:
            image_file = sys.argv[1]

        # Authenticate Azure AI Vision client
        cv_client = ImageAnalysisClient(
            endpoint=ai_endpoint,
            credential=AzureKeyCredential(ai_key)
        )

        # Read image bytes
        with open(image_file, "rb") as f:
            image_data = f.read()

        print(f"\n🔍 Reading text in: {image_file}")

        # Analyze the image
        result = cv_client.analyze(
            image_data=image_data,
            visual_features=[VisualFeatures.READ]
        )

        # Print detected text
        if result.read is not None:
            print("\n📝 Text Detected:")
            for line in result.read.blocks[0].lines:
                print(f" {line.text}")

            # Annotate detected lines
            annotate_lines(image_file, result.read)

            print("\n🔤 Individual Words:")
            for line in result.read.blocks[0].lines:
                for word in line.words:
                    print(f"  {word.text} (Confidence: {word.confidence:.2f}%)")

            # Annotate words
            annotate_words(image_file, result.read)

    except Exception as ex:
        print("\n❌ Error:", ex)


def annotate_lines(image_file, detected_text):
    print('\n🖼️ Annotating lines of text...')

    image = Image.open(image_file)
    fig = plt.figure(figsize=(image.width / 100, image.height / 100))
    plt.axis('off')
    draw = ImageDraw.Draw(image)
    color = 'cyan'

    for line in detected_text.blocks[0].lines:
        r = line.bounding_polygon
        rectangle = [(r[0].x, r[0].y), (r[1].x, r[1].y), (r[2].x, r[2].y), (r[3].x, r[3].y)]
        draw.polygon(rectangle, outline=color, width=3)

    plt.imshow(image)
    plt.tight_layout(pad=0)
    output = 'lines.jpg'
    fig.savefig(output)
    print(f'✅ Saved: {output}')


def annotate_words(image_file, detected_text):
    print('\n🖼️ Annotating individual words...')

    image = Image.open(image_file)
    fig = plt.figure(figsize=(image.width / 100, image.height / 100))
    plt.axis('off')
    draw = ImageDraw.Draw(image)
    color = 'cyan'

    for line in detected_text.blocks[0].lines:
        for word in line.words:
            r = word.bounding_polygon
            rectangle = [(r[0].x, r[0].y), (r[1].x, r[1].y), (r[2].x, r[2].y), (r[3].x, r[3].y)]
            draw.polygon(rectangle, outline=color, width=3)

    plt.imshow(image)
    plt.tight_layout(pad=0)
    output = 'words.jpg'
    fig.savefig(output)
    print(f'✅ Saved: {output}')


if __name__ == "__main__":
    main()
