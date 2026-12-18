"""Class names the CPU edge student is trained on, and names deliberately kept from it.

`COCO` names are supervised by the COCO 2017 human boxes. `DISTILLED` names are supervised only by
pseudo-labels from the OmDet-Turbo teacher. `UNSEEN` names are LVIS categories that get no
supervision at all, neither boxes nor the name; they exist to measure what the student does for
text it was not trained on.

`DISTILLED` includes every name of the 15-prompt DAVIS vocabulary that COCO does not have (camel,
goat, pig, fish, box, gun): the deployment vocabulary is meant to be covered.
"""

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]  # fmt: skip

DISTILLED = [
    "camel", "goat", "pig", "fish", "box", "gun",
    "chicken", "goose", "swan", "bull", "calf", "pony", "puppy", "kitten", "lamb", "donkey",
    "seabird", "eagle", "flamingo", "ostrich", "pelican", "crab", "alligator", "rhinoceros",
    "hippopotamus", "giant panda", "raccoon", "hamster",
    "minivan", "pickup truck", "jeep", "motor scooter", "cart", "tractor", "trailer truck", "taxi",
    "race car", "ambulance", "golf cart", "wagon", "canoe", "helicopter", "forklift", "bulldozer",
    "school bus", "tricycle", "baby buggy", "go-kart",
    "basket", "bucket", "barrel", "crate", "bag", "duffel bag", "shopping bag", "trash can",
    "helmet", "hat", "baseball cap", "shoe", "boot", "glove", "jacket", "shirt", "jeans", "shorts",
    "skirt", "dress", "sunglasses", "goggles", "belt", "scarf", "watch",
    "flag", "balloon", "drum", "camera", "microphone", "ball", "football", "basketball",
    "soccer ball", "volleyball", "tennis ball", "racket", "golf club", "ski pole", "paddle",
    "surfing wetsuit", "life jacket", "parachute", "rope", "pole", "cone", "ramp", "hose",
    "sword", "rifle", "pistol", "bow", "hammer", "shovel", "axe", "chainsaw",
    "doll", "toy", "stool", "armchair", "cabinet", "television camera", "speaker", "telephone",
    "mug", "can", "jar", "pot", "pan", "plate", "tray", "pitcher", "blanket", "towel",
    "street sign", "street light", "fireplug", "mailbox", "fence", "statue", "fountain", "tent",
    "awning", "banner", "poster",
]  # fmt: skip

UNSEEN = [
    "deer", "monkey", "rabbit", "duck", "turtle", "lion", "owl", "frog", "squirrel", "pigeon",
    "parrot", "polar bear", "lamp", "ladder", "tripod", "wheelchair", "broom", "guitar", "candle",
    "pillow", "fan", "ring", "necklace", "wheel",
]  # fmt: skip

TRAIN_NAMES = COCO + DISTILLED
assert len(set(TRAIN_NAMES + UNSEEN)) == len(TRAIN_NAMES) + len(UNSEEN)
