"""Pick and download non-pet photos from the Open Images validation set (images CC BY 2.0) for the pet check.

1,200 at random from images with no verified Cat or Dog label, plus 300 more that carry a verified
animal label other than cat or dog (the hard cases). Keeps the attribution of every image used.
Usage: python -I src/get_open_images.py
"""
import concurrent.futures as cf
import os
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "outside", "open_images")
OUT = os.path.join(D, "images")
SEED = 2027
ANIMALS = ["Animal", "Bird", "Horse", "Rabbit", "Squirrel", "Fox", "Bear", "Cattle", "Sheep", "Goat", "Pig", "Deer", "Monkey",
           "Lion", "Tiger", "Elephant", "Fish", "Duck", "Chicken", "Hamster", "Raccoon", "Insect", "Reptile", "Mouse",
           "Parrot", "Owl", "Zebra", "Giraffe", "Leopard", "Cheetah", "Kangaroo", "Koala", "Otter", "Red panda", "Panda",
           "Lizard", "Snake", "Turtle", "Frog", "Butterfly", "Penguin", "Goose", "Swan", "Camel", "Alpaca", "Hedgehog"]


def fetch(i):
    dst = os.path.join(OUT, f"{i}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return i, True
    try:
        with urllib.request.urlopen(f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg", timeout=60) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        return i, True
    except Exception as e:
        return i, f"{type(e).__name__}: {e}"


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(os.path.join(D, "validation-images-with-rotation.csv"))
    lab = pd.read_csv(os.path.join(D, "validation-annotations-human-imagelabels.csv"))
    cls = pd.read_csv(os.path.join(D, "class-descriptions.csv"), header=None, names=["mid", "name"])
    mid = dict(zip(cls.name, cls.mid))
    pos = lab[lab.Confidence == 1]
    # anything a person marked as cat, dog (or a generic pet/carnivore label that could hide one) is kept out
    risky = [mid[n] for n in ("Cat", "Dog", "Pet", "Carnivore", "Mammal", "Kitten", "Puppy", "Felidae", "Canidae", "Dog breed",
                              "Cat-like mammal", "Dog-like mammal", "Whiskers", "Snout", "Fur", "Small to medium-sized cats")
             if n in mid]
    pet_ids = set(pos[pos.LabelName.isin(risky)].ImageID)
    animal_mids = {mid[n] for n in ANIMALS if n in mid}
    animal_ids = set(pos[pos.LabelName.isin(animal_mids)].ImageID) - pet_ids
    ok = meta[~meta.ImageID.isin(pet_ids) & meta.License.str.contains("creativecommons.org/licenses/by/2.0", na=False)]
    hard = ok[ok.ImageID.isin(animal_ids)].sample(300, random_state=SEED)
    rest = ok[~ok.ImageID.isin(hard.ImageID)].sample(1200, random_state=SEED)
    use = pd.concat([rest.assign(kind="random"), hard.assign(kind="other_animal")])
    use.loc[use.ImageID.isin(animal_ids), "kind"] = "other_animal"
    # home-style cats and dogs (verified Cat or Dog label, not both), as extra positives for the pet check
    cat_ids = set(pos[pos.LabelName == mid["Cat"]].ImageID)
    dog_ids = set(pos[pos.LabelName == mid["Dog"]].ImageID)
    lic = meta.License.str.contains("creativecommons.org/licenses/by/2.0", na=False)
    cats = meta[meta.ImageID.isin(cat_ids - dog_ids) & lic]
    dogs = meta[meta.ImageID.isin(dog_ids - cat_ids) & lic]
    cats = cats.sample(min(500, len(cats)), random_state=SEED)
    dogs = dogs.sample(min(500, len(dogs)), random_state=SEED)
    use = pd.concat([use, cats.assign(kind="pet_cat"), dogs.assign(kind="pet_dog")])
    print(f"validation images {len(meta)}; kept out as possible pets {len(pet_ids)}; licence values among used: "
          f"{use.License.value_counts().to_dict()}; kinds {use.kind.value_counts().to_dict()}")
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch, use.ImageID))
    failed = {i: r for i, r in res if r is not True}
    use = use[~use.ImageID.isin(failed)]
    os.makedirs(os.path.join(ROOT, "results", "outside"), exist_ok=True)
    use[["ImageID", "kind", "OriginalLandingURL", "License", "Author", "AuthorProfileURL", "Title"]].to_csv(
        os.path.join(ROOT, "results", "outside", "open_images_used.csv"), index=False)
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print(f"downloaded {len(use)} images, {size / 1e6:.0f} MB; failed {len(failed)}: {list(failed.items())[:3]}")


if __name__ == "__main__":
    main()
