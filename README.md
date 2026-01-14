 ConfiSense

ConfiSense is an interview practice web app that gauges how confidently you speak. The React front end lets you record or upload a response, and a Flask API uses machine-learning models to analyze the recording.

## How it works

- **Audio** – checks steadiness of volume, pace and other speech dynamics.
- **Text** – transcribes what you said, flags fillers and measures sentiment.
- **Visual** – looks for eye contact, face presence and head movement.

The backend blends these cues into an overall confidence score that the UI shows so you can track improvements over time.

## Run locally

### Backend

1. Install Python packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the Flask API:

   ```bash
   flask run
   ```

### Frontend

1. Install Node packages:

   ```bash
   cd app
   npm install
   ```

2. Launch the development server:

   ```bash
   npm run dev
   ```