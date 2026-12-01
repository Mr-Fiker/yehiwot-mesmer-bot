import asyncio
import os
import edge_tts

SAMPLE_TEXT = (
    "ጊዜው ሲከብድ፣ ፈገግታህ ሲጠፋ፣ ሩቅ የነበሩ ሁሉ ዛሬ ይርቃሉ። "
    "እውነተኛ ወዳጅ ግን ቃል ሳይተነፍስ፣ በዝምታ መጥቶ ትከሻውን ይሰጥሃል።"
)

NARRATOR_PROFILES = [
    {
        "file": "audition_1_ameha_deep_calm.mp3",
        "voice": "am-ET-AmehaNeural",
        "rate": "-22%",
        "pitch": "-6Hz",
        "desc": "Ameha — Deep, grounded, unhurried (less youthful than slower/higher settings)",
    },
    {
        "file": "audition_2_ameha_steady_storyteller.mp3",
        "voice": "am-ET-AmehaNeural",
        "rate": "-16%",
        "pitch": "-3Hz",
        "desc": "Ameha — Natural, conversational storyteller pace",
    },
    {
        "file": "audition_3_ameha_brisk_clear.mp3",
        "voice": "am-ET-AmehaNeural",
        "rate": "-10%",
        "pitch": "-2Hz",
        "desc": "Ameha — Crisp, direct, modern short-form narration",
    },
    {
        "file": "audition_4_mekdes_warm_reflective.mp3",
        "voice": "am-ET-MekdesNeural",
        "rate": "-20%",
        "pitch": "-3Hz",
        "desc": "Mekdes — Soft, warm, reflective female tone",
    },
    {
        "file": "audition_5_mekdes_gentle_poetic.mp3",
        "voice": "am-ET-MekdesNeural",
        "rate": "-15%",
        "pitch": "+0Hz",
        "desc": "Mekdes — Clear, gentle, poised delivery",
    },
]


async def main():
    out_dir = "auditions"
    os.makedirs(out_dir, exist_ok=True)

    for idx, p in enumerate(NARRATOR_PROFILES, start=1):
        out_path = os.path.join(out_dir, p["file"])
        comm = edge_tts.Communicate(SAMPLE_TEXT, voice=p["voice"], rate=p["rate"], pitch=p["pitch"])
        await comm.save(out_path)
        print(f"[{idx}] {out_path} -> {p['desc']}")

    print(f"\nDone! Open the '{out_dir}' folder and listen to each file to pick your favorite.")


if __name__ == "__main__":
    asyncio.run(main())