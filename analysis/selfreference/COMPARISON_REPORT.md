
PIPELINE COMPARISON REPORT
========================

Subject: sub-rtbpd001
Session: ses-nf1
Analysis Date: 2026-06-04 10:13:37.964634

RAW FSL PIPELINE (run_singlesubject_level1.py)
----------------------------------------------
Input:          Raw BOLD from rawdata/ directory
Preprocessing:  FSL FEAT (motion correction, smoothing)
Registration:   FSL to MNI152 2mm standard space
Confounds:      Motion parameters only (from FEAT)
Output Space:   MNI152 2mm

fMRIPrep PIPELINE (run_singlesubject_fmriprep_level1.py)
----------------------------------------------
Input:          BIDS-formatted raw BOLD data
Preprocessing:  fMRIPrep comprehensive pipeline:
                - HMC motion correction with FSL MCFLIRT
                - B0 unwarping with fmap correction
                - Slice timing correction
                - Coregistration to T1w and standard space
                - Smoothing (as needed)
Confounds:      Comprehensive from fMRIPrep:
                - 6 motion parameters (translation, rotation)
                - Frame-wise displacement
                - DVARS (temporal variance)
                - ICA-AROMA motion components (if available)
Output Space:   MNI152NLin6Asym 2mm (non-linear registration)

KEY DIFFERENCES
---------------
1. Registration: FSL linear vs fMRIPrep non-linear
   Impact: Better anatomical correspondence with fMRIPrep
   
2. B0 Correction: Not included in raw FSL vs included in fMRIPrep
   Impact: Reduced geometric distortion with fMRIPrep
   
3. Confound Handling: Basic motion vs comprehensive
   Impact: Better motion artifact removal with fMRIPrep
   
4. Speed: Raw FSL faster vs fMRIPrep more comprehensive

RECOMMENDATION
--------------
For publication-quality results, use fMRIPrep outputs due to:
- Non-linear registration to standard space
- B0 fieldmap correction
- Comprehensive confound handling
- BIDS compliance
- Reproducibility

For quick checks/exploratory analysis, either pipeline is acceptable.

Generated timing files and FSF configurations for both pipelines:
- Raw FSL: /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1
- fMRIPrep: /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/fmriprep

