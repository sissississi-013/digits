"""List which clips currently have a footage proxy, for the UI to grey out the rest."""
import glob, json, os
ids=sorted(os.path.basename(p)[:-4] for p in glob.glob("app/video/*.mp4"))
json.dump(ids, open("app/data/video_index.json","w"))
print(f"{len(ids)} clips have a footage proxy")
