from dotenv import load_dotenv
import os
import sys
from PIL import Image, ImageDraw
from matplotlib import pyplot as plt

# Azure Face SDK
from azure.cognitiveservices.vision.face import FaceClient
from azure.cognitiveservices.vision.face.models import FaceAttributeType
from msrest.authentication import CognitiveServicesCredentials


def main():

    # Clear the console
    os.system('cls' if os.name == 'nt' else 'clear')

    try:
        # Load config
        load_dotenv()
        cog_endpoint = os.getenv('AI_SERVICE_ENDPOINT')
        cog_key = os.getenv('AI_SERVICE_KEY')

        if not cog_endpoint or not cog_key:
            raise Exception("Missing AI_SERVICE_ENDPOINT or AI_SERVICE_KEY in .env")

        # Image file
        image_file = 'images/face1.jpg'
        if len(sys.argv) > 1:
            image_file = sys.argv[1]

        # Authenticate Face client
        face_client = FaceClient(
            endpoint=cog_endpoint,
            credentials=CognitiveServicesCredentials(cog_key)
        )

        # Facial attributes to retrieve
        features = [
            FaceAttributeType.head_pose,
            FaceAttributeType.occlusion,
            FaceAttributeType.accessories
        ]

        # Detect faces
        with open(image_file, mode="rb") as image_data:
            detected_faces = face_client.face.detect_with_stream(
                image=image_data,
                detection_model='detection_01',     # string, not enum
                recognition_model='recognition_04', # string, not enum
                return_face_id=False,
                return_face_attributes=features,
            )

        if not detected_faces:
            print("No faces detected.")
            return

        print(f"{len(detected_faces)} face(s) detected.\n")

        # Print attributes
        for idx, face in enumerate(detected_faces, start=1):
            attrs = face.face_attributes
            print(f"Face {idx}:")
            print(f"  Head Pose (Yaw):   {attrs.head_pose.yaw}")
            print(f"  Head Pose (Pitch): {attrs.head_pose.pitch}")
            print(f"  Head Pose (Roll):  {attrs.head_pose.roll}")
            print(f"  Forehead occluded?: {attrs.occlusion.forehead_occluded}")
            print(f"  Eye occluded?:      {attrs.occlusion.eye_occluded}")
            print(f"  Mouth occluded?:    {attrs.occlusion.mouth_occluded}")
            print("  Accessories:")
            for accessory in attrs.accessories:
                print(f"    - {accessory.type}")

        # Draw rectangles around faces
        annotate_faces(image_file, detected_faces)

    except Exception as ex:
        print("Error:", ex)


def annotate_faces(image_file, detected_faces):
    print('\nAnnotating faces in image...')

    image = Image.open(image_file)
    fig = plt.figure(figsize=(8, 6))
    plt.axis('off')
    draw = ImageDraw.Draw(image)
    color = 'lightgreen'

    for idx, face in enumerate(detected_faces, start=1):
        r = face.face_rectangle
        box = ((r.left, r.top), (r.left + r.width, r.top + r.height))
        draw.rectangle(box, outline=color, width=4)
        plt.annotate(f"Face {idx}", (r.left, r.top), backgroundcolor=color)

    plt.imshow(image)
    outputfile = 'detected_faces.jpg'
    fig.savefig(outputfile)
    print(f'Results saved in {outputfile}\n')


if __name__ == "__main__":
    main()
