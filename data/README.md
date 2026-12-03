# Dataset folder

Place your images here in this structure:

```
data/
├── fire/       <- images that contain fire
└── no_fire/    <- images without fire (forests, rooms, sunsets, cities...)
```

Search Kaggle for "fire detection dataset" / "fire and non-fire images",
download one, and sort it into these two folders. Include some hard negatives
(sunsets, red lights, orange objects) so the model does not learn "orange = fire".
