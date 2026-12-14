## IITK - Signal Sprint Hackathon

### Summary
Provided is a working model to identify the bin structure and charactersitics mentioned in the problem statement by fine-tuning EfficientNetB0 backbone with dataset obtained from around the campus with lighting, exposure, orientation, blurring and other expected invariances taken into account. Image is first pre-processed and normalised according to the backbones standard, uneveness in the dataset is solved by focal loss along with weighted BCE to reduce false positives. 



