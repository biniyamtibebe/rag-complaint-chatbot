import requests

# URL of the data to download
url = "C:\Users\hp\Downloads\complaints.csv\complaints"  # Replace with the actual URL

# Send a GET request to the URL
response = requests.get(url)

# Check if the request was successful (HTTP status code 200)
if response.status_code == 200:
    # Write the content to a file
    with open("data.csv", "wb") as file:
        file.write(response.content)
    print("Data downloaded successfully!")
else:
    print(f"Failed to download data. Status code: {response.status_code}")