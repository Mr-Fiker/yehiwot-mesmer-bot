import os
import sys
import json
import argparse
import requests

GRAPH_VERSION = "v21.0"


def publish_reel_to_facebook(mp4_path: str, description: str, page_id: str, access_token: str):
    if not os.path.isfile(mp4_path) or os.path.getsize(mp4_path) == 0:
        raise FileNotFoundError(f"Video file not found or empty: {mp4_path}")

    base_url = f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/video_reels"

    # Phase 1: Start upload session
    start_resp = requests.post(
        base_url,
        data={"upload_phase": "start", "access_token": access_token},
        timeout=60,
    )
    start_resp.raise_for_status()
    start_data = start_resp.json()
    video_id = start_data["video_id"]
    upload_url = start_data["upload_url"]
    print(f"Started FB Reel upload session: video_id={video_id}")

    # Phase 2: Upload raw MP4 bytes
    file_size = os.path.getsize(mp4_path)
    with open(mp4_path, "rb") as f:
        video_bytes = f.read()

    upload_resp = requests.post(
        upload_url,
        headers={
            "Authorization": f"OAuth {access_token}",
            "offset": "0",
            "file_size": str(file_size),
        },
        data=video_bytes,
        timeout=300,
    )
    upload_resp.raise_for_status()
    print("Uploaded MP4 bytes to Facebook.")

    # Phase 3: Finish and publish
    finish_resp = requests.post(
        base_url,
        data={
            "upload_phase": "finish",
            "video_id": video_id,
            "video_state": "PUBLISHED",
            "description": description[:2200],
            "access_token": access_token,
        },
        timeout=60,
    )
    finish_resp.raise_for_status()
    print(f"Published FB Reel successfully: {finish_resp.json()}")
    return finish_resp.json()


def main():
    parser = argparse.ArgumentParser(description="Publish a Reel MP4 to a Facebook Page via Graph API")
    parser.add_argument("--mp4", required=True, help="Path to MP4 video file")
    parser.add_argument("--caption-file", default=None, help="Path to UTF-8 caption text file")
    parser.add_argument("--caption", default="የሕይወት መስመር #የሕይወትመስመር #ስነልቦና #Ethiopia", help="Fallback caption text")
    args = parser.parse_args()

    page_id = os.environ.get("FB_PAGE_ID", "").strip()
    access_token = os.environ.get("FB_PAGE_ACCESS_TOKEN", "").strip()
    if not page_id or not access_token:
        raise EnvironmentError("Missing FB_PAGE_ID or FB_PAGE_ACCESS_TOKEN environment variables.")

    caption = args.caption
    if args.caption_file and os.path.isfile(args.caption_file):
        with open(args.caption_file, "r", encoding="utf-8") as f:
            caption = f.read().strip()

    publish_reel_to_facebook(args.mp4, caption, page_id, access_token)


if __name__ == "__main__":
    main()
