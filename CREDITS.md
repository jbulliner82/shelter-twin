# Credits

- **Animal photos and records:** PetFinder.my starter datasets, used with credit for this competition demo.
- **Image model:** DINOv2 ViT-S/14 by Meta AI Research (Apache 2.0), via the timm library weights
  `vit_small_patch14_dinov2.lvd142m` (https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m).
- **In-browser runtime:** onnxruntime-web 1.31.1 by Microsoft (MIT).
- **Open Images Dataset (Google):** 2,343 photos from the validation split, each licensed CC BY 2.0 by its author
  (https://creativecommons.org/licenses/by/2.0/), were used to train and test the "is this a cat or dog?" check and
  the dog-or-cat guess. No Open Images photo is included in the site. The author, title and source page of every
  photo used are listed in `results/outside/open_images_used.csv`. Dataset: https://storage.googleapis.com/openimages/web/index.html
- **Oxford-IIIT Pet Dataset** (Parkhi, Vedaldi, Zisserman, Jawahar; CC BY-SA 4.0): used for evaluation only, as
  stand-in "visitor" photos. Never trained on and not included in the site or in any model.
  https://www.robots.ox.ac.uk/~vgg/data/pets/
- **Clinic prices:** SPCA Selangor published clinic rates (https://www.spca.org.my/what-we-do/spay-neuter/). Food cost
  is our own estimate inside a published range (https://www.imoney.my/articles/guide-to-pet-expenses-malaysia).
- Full licence table: LICENSES.md.
