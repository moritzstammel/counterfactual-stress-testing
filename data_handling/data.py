import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
import numpy as np
from skimage import io
from torchvision import transforms
from torchvision.transforms import functional as F

from config.paths import CF_IMAGES_DIR

# --- Helper Functions (included for completeness) ---
def collate_fn_skip_none(batch):
    """Collate function that filters out None values."""
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

def log_broken_image(image_path, log_file="broken_images.log"):
    """Logs the path of a broken image to a file."""
    with open(log_file, "a") as f:
        f.write(f"{image_path}\n")

# --- 1. Dedicated Data Preparation Function ---
def prepare_padchest_csv(csv_file):
    """Loads and filters the PadChest CSV file."""
    print("Loading and preparing the master DataFrame...")
    df = pd.read_csv(csv_file, low_memory=False)
    
    # List of known invalid or problematic images
    invalid_filenames = [ "216840111366964013829543166512013353113303615_02-092-190.png", "216840111366964013962490064942014134093945580_01-178-104.png", "216840111366964012989926673512011151082430686_00-157-045.png", "216840111366964012558082906712009327122220177_00-102-064.png", "216840111366964012959786098432011033083840143_00-176-115.png", "216840111366964012373310883942009152114636712_00-102-045.png", "216840111366964012487858717522009280135853083_00-075-001.png", "216840111366964012819207061112010307142602253_04-014-084.png", "216840111366964012989926673512011074122523403_00-163-058.png", "216840111366964013590140476722013058110301622_02-056-111.png", "216840111366964012339356563862009072111404053_00-043-192.png", "216840111366964013590140476722013043111952381_02-065-198.png", "216840111366964012819207061112010281134410801_00-129-131.png", "216840111366964013686042548532013208193054515_02-026-007.png", "216840111366964012989926673512011083134050913_00-168-009.png",]
    df = df[~df["ImageID"].isin(invalid_filenames)]
    
    df = df[df["Projection"] == "PA"].copy()
    df = df[df["Pediatric"] == "No"].copy()
    df = df[df["PatientSex_DICOM"].isin(["M", "F"])].copy()

    def process_labels(row_labels, target_label):
        if isinstance(row_labels, str):
            list_labels = row_labels.strip("[]").replace("'", "").split(',')
            list_labels = [label.strip() for label in list_labels]
            return target_label in list_labels
        return False
        
    df['exclude'] = df['Labels'].apply(lambda x: process_labels(x, 'exclude'))
    df['suboptimal study'] = df['Labels'].apply(lambda x: process_labels(x, 'suboptimal study'))
    df = df[~df['exclude']]
    df = df[~df['suboptimal study']]

    df["ScannerType"] = df["Manufacturer_DICOM"].apply(lambda x: "Phillips" if x == "PhilipsMedicalSystems" else "Imaging")
    df["pneumonia"] = df['Labels'].apply(lambda x: process_labels(x, 'pneumonia')).astype(int)
    df["Sex"] = df["PatientSex_DICOM"]
    
    # Compute Age from PatientBirth (year) and StudyDate_DICOM (YYYYMMDD)
    df["StudyYear"] = df["StudyDate_DICOM"].astype(str).str[:4].astype(float)
    df["Age"] = df["StudyYear"] - df["PatientBirth"]
    # Don't filter - keep all samples so counterfactuals remain available
    
    # Bin Age into groups (invalid ages get "unknown" to keep them in matching)
    df["AgeBin"] = pd.cut(df["Age"], bins=[0, 40, 60, 80, 120], labels=["0-40", "40-60", "60-80", "80+"])
    df["AgeBin"] = df["AgeBin"].cat.add_categories(["unknown"]).fillna("unknown")
   
    return df

# --- 2. PadChestDataset Class ---
class PadChestDataset(Dataset):
    def __init__(self, df, image_dir, transform=None, use_sex_counterfactuals=False, use_scanner_counterfactuals=False):
        self.df = df
        self.image_dir = image_dir
        self.counterfactual_dir = str(CF_IMAGES_DIR) + os.sep
        self.transform = transform
        self.image_ids = df["ImageID"].values
        self.labels = df["pneumonia"].values
        self.patient_ids = df["PatientID"].values
        self.sex = df["Sex"].values
        self.scanners = df["ScannerType"].values
        self.use_sex_counterfactuals = use_sex_counterfactuals
        self.use_scanner_counterfactuals = use_scanner_counterfactuals

    def __len__(self):
        return len(self.df)

    def read_image_as_pil(self, idx):
        # Counterfactual file layouts (see causal_models/save_*_cf.py):
        #  * single-attribute (save_padchest_scanner_cf.py), flat, keyed on ImageID:
        #      CF_IMAGES_DIR/{image_id_without_ext}_sc_cf.png   (scanner intervention)
        #      CF_IMAGES_DIR/{image_id_without_ext}_sex_cf.png  (sex intervention)
        #  * composite / dual (save_padchest_dual_cf.py), grouped by original subgroup:
        #      CF_IMAGES_DIR/dual/{sex}_{scanner}/{image_id}.png
        #      where sex in {male,female}, scanner in {imaging,phillips}.
        image_id = self.image_ids[idx]
        stem = image_id[:-4] if image_id.endswith(".png") else image_id
        if self.use_sex_counterfactuals and self.use_scanner_counterfactuals:
            sex = "male" if self.sex[idx] == "M" else "female"
            scanner = "imaging" if self.scanners[idx] == "Imaging" else "phillips"
            fname = image_id if image_id.endswith(".png") else f"{image_id}.png"
            image_path = os.path.join(self.counterfactual_dir, "dual", f"{sex}_{scanner}", fname)
        elif self.use_sex_counterfactuals:
            image_path = os.path.join(self.counterfactual_dir, f"{stem}_sex_cf.png")
        elif self.use_scanner_counterfactuals:
            image_path = os.path.join(self.counterfactual_dir, f"{stem}_sc_cf.png")
        else:
            image_path = os.path.join(self.image_dir, self.image_ids[idx])
        
        try:
            img_array = io.imread(image_path, as_gray=True)
        except Exception:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            pil_img = Image.open(image_path).convert('L')
            img_array = np.array(pil_img)
            ImageFile.LOAD_TRUNCATED_IMAGES = False

        max_val = img_array.max()
        if max_val > 0:
            img_array = img_array / max_val
        
        pil_image = Image.fromarray((img_array * 255).astype(np.uint8))
        return pil_image.convert("RGB")

    def __getitem__(self, idx):
        try:
            image = self.read_image_as_pil(idx)
        except Exception as e:
            image_path = os.path.join(self.image_dir, self.image_ids[idx])
            print(f"ERROR: Could not load image {image_path}. Error: {e}. Skipping.", flush=True)
            log_broken_image(image_path)
            return None
        
        image_tensor = self.transform(image) if self.transform else image
        
        return {
            'x': image_tensor,
            'y': torch.tensor(self.labels[idx], dtype=torch.long),
            'scanner': self.scanners[idx],
            'sex': self.sex[idx],
            'patient_id': self.patient_ids[idx]
        }

# --- 3. REFACTORED DataModule Class ---
class PadChestDataModule:
    def __init__(self, csv_file, image_dir, batch_size, num_workers=6):
        """Initializes the DataModule."""
        self.csv_file = csv_file
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.label_col = "pneumonia" # Default label for sampling

        self.transforms = {
            'train': transforms.Compose([
                transforms.Resize((224, 224), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
            'val': transforms.Compose([
                transforms.Resize((224, 224), antialias=True),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
        }

    
    def setup(self, split_on="Sex", split_values=("F", "M"), test_limit:int = None, stratify_on=None):
            """
            Prepares the data and performs patient-aware splits based on a specified attribute.

            Args:
                split_on (str): The column name in the master CSV to split the data on (e.g., "Scanner", "Sex").
                split_values (tuple): A tuple containing the two values from the `split_on` column
                                    to create the two groups (Group A and Group B).
                stratify_on (list): List of variables to stratify matching on.
                                   Options: "label", "sex", "age"
                                   Examples: [], ["label"], ["label", "sex"], ["label", "sex", "age"]
                                   Default None = ["label", "sex", "age"] for full stratification.
            """
            self.split_on = split_on
            self.group_a_value, self.group_b_value = split_values
            self.use_scanner_counterfactuals = (split_on == "ScannerType")
            self.use_sex_counterfactuals= (split_on == "Sex")
            
            # Default to full stratification if not specified
            if stratify_on is None:
                stratify_on = ["label", "sex", "age"]
            self.stratify_on = [s.lower() for s in stratify_on]

            master_df = prepare_padchest_csv(self.csv_file)
            print("Performing patient-aware data split...")
            unique_patient_ids = master_df.PatientID.unique()
            train_val_ids, test_ids = train_test_split(unique_patient_ids, test_size=0.20, random_state=33)
            train_ids, val_ids = train_test_split(train_val_ids, test_size=0.10, random_state=33)

            train_df = master_df[master_df.PatientID.isin(train_ids)]
            val_df = master_df[master_df.PatientID.isin(val_ids)]
            test_df = master_df[master_df.PatientID.isin(test_ids)]

            # Generalized splitting logic
            self.train_df_a = train_df[train_df[self.split_on] == self.group_a_value]
            self.val_df_a = val_df[val_df[self.split_on] == self.group_a_value]
            self.val_df_b = val_df[val_df[self.split_on] == self.group_b_value]

            self.test_df_a = test_df[test_df[self.split_on] == self.group_a_value]
            self.test_df_b = test_df[test_df[self.split_on] == self.group_b_value]

            if test_limit is not None:
                self.test_df_a = self.test_df_a.sample(test_limit)
                self.test_df_b = self.test_df_b.sample(test_limit)



            print(f"\nSplitting on attribute: '{self.split_on}'")
            print(f"Group A ('in-distribution'): {self.group_a_value}")
            print(f"Group B ('out-of-distribution'): {self.group_b_value}\n")

            print(f"Training samples (Group A): {len(self.train_df_a)}")
            print(f"Validation samples (Group A): {len(self.val_df_a)}")
            print(f"OOD Validation samples (Group B): {len(self.val_df_b)}")
            print(f"Test samples (Group A): {len(self.test_df_a)}")
            print(f"Test samples (Group B): {len(self.test_df_b)}\n")

            # --- Print Initial Distributions ---
            print("\n--- Initial Distributions in Each Dataset ---")
            print("Test (Group A) - Label Distribution:")
            print(self.test_df_a['pneumonia'].value_counts(normalize=True))
            print("\nTest (Group A) - Sex Distribution:")
            print(self.test_df_a['Sex'].value_counts(normalize=True))
            print("\nTest (Group A) - Age Distribution:")
            print(self.test_df_a['AgeBin'].value_counts(normalize=True).sort_index())
            print("\nTest (Group B) - Label Distribution:")
            print(self.test_df_b['pneumonia'].value_counts(normalize=True))
            print("\nTest (Group B) - Sex Distribution:")
            print(self.test_df_b['Sex'].value_counts(normalize=True))
            print("\nTest (Group B) - Age Distribution:")
            print(self.test_df_b['AgeBin'].value_counts(normalize=True).sort_index())
            print("-" * 40 + "\n")

            # --- Stratified Matching based on stratify_on flags ---
            if len(self.stratify_on) == 0:
                print("--- No Stratification: Using all samples from Test Set B ---")
                print(f"Samples in Test Set B: {len(self.test_df_b)}")
            else:
                # Build strata column dynamically based on stratify_on
                strata_vars = []
                strata_labels = []
                if "label" in self.stratify_on:
                    strata_vars.append('pneumonia')
                    strata_labels.append('Pneumonia')
                if "sex" in self.stratify_on:
                    strata_vars.append('Sex')
                    strata_labels.append('Sex')
                if "age" in self.stratify_on:
                    strata_vars.append('AgeBin')
                    strata_labels.append('AgeBin')
                
                print(f"--- Matching Test Set B to Test Set A on ({', '.join(strata_labels)}) Strata ---")
                
                # Create strata column
                self.test_df_a = self.test_df_a.copy()
                self.test_df_b = self.test_df_b.copy()
                
                def build_strata(df, vars_list):
                    strata = df[vars_list[0]].astype(str)
                    for var in vars_list[1:]:
                        strata = strata + '_' + df[var].astype(str)
                    return strata
                
                self.test_df_a['strata'] = build_strata(self.test_df_a, strata_vars)
                self.test_df_b['strata'] = build_strata(self.test_df_b, strata_vars)
                
                # Get target distribution from Test Set A
                strata_dist_a = self.test_df_a['strata'].value_counts(normalize=True)
                print(f"Number of strata in Test A: {len(strata_dist_a)}")
                print("Target strata distribution (from Test A):")
                print(strata_dist_a.head(10))
                if len(strata_dist_a) > 10:
                    print(f"... and {len(strata_dist_a) - 10} more strata")
                
                # Get counts in Test Set B per stratum
                strata_counts_b = self.test_df_b['strata'].value_counts()
                
                # Find limiting stratum to determine max total size
                ratios = []
                missing_strata = []
                for stratum, target_prop in strata_dist_a.items():
                    if target_prop > 0:
                        available_count = strata_counts_b.get(stratum, 0)
                        if available_count == 0:
                            missing_strata.append(stratum)
                            continue
                        ratios.append(available_count / target_prop)
                
                if missing_strata:
                    print(f"\nWARNING: {len(missing_strata)} strata missing in Test B (will be excluded from matching)")
                
                if ratios:
                    new_total_size = min(ratios)
                    
                    # Sample from each stratum proportionally
                    matched_dfs = []
                    for stratum, target_prop in strata_dist_a.items():
                        if stratum in missing_strata:
                            continue
                        n_to_sample = int(new_total_size * target_prop)
                        df_stratum = self.test_df_b[self.test_df_b['strata'] == stratum]
                        if n_to_sample > 0 and len(df_stratum) > 0:
                            matched_dfs.append(df_stratum.sample(n=min(n_to_sample, len(df_stratum)), random_state=33))
                    
                    if matched_dfs:
                        self.test_df_b = pd.concat(matched_dfs).sample(frac=1, random_state=33).reset_index(drop=True)
                    
                    print(f"\nSamples remaining in Test Set B: {len(self.test_df_b)}")
                    print("\nMatched Test (Group B) - Label Distribution:")
                    print(self.test_df_b['pneumonia'].value_counts(normalize=True))
                    print("\nMatched Test (Group B) - Sex Distribution:")
                    print(self.test_df_b['Sex'].value_counts(normalize=True))
                    print("\nMatched Test (Group B) - Age Distribution:")
                    print(self.test_df_b['AgeBin'].value_counts(normalize=True).sort_index())
                else:
                    print("Could not perform stratified matching - no common strata found")
            print("-" * 40 + "\n")

            # --- Create Datasets ---
            self.train_dataset = PadChestDataset(self.train_df_a, self.image_dir, self.transforms['train'])
            self.val_dataset = PadChestDataset(self.val_df_a, self.image_dir, self.transforms['val'])
            self.ood_val_dataset = PadChestDataset(self.val_df_b, self.image_dir, self.transforms['val'])
            self.test_a_dataset = PadChestDataset(self.test_df_a, self.image_dir, self.transforms['val'])
            self.test_b_dataset = PadChestDataset(self.test_df_b, self.image_dir, self.transforms['val'])
            self.cf_test_a_dataset = PadChestDataset(self.test_df_a, self.image_dir, self.transforms['val'], use_scanner_counterfactuals=self.use_scanner_counterfactuals, use_sex_counterfactuals=self.use_sex_counterfactuals)            
            self.cf_test_b_dataset = PadChestDataset(self.test_df_b, self.image_dir, self.transforms['val'], use_scanner_counterfactuals=self.use_scanner_counterfactuals, use_sex_counterfactuals=self.use_sex_counterfactuals)            

            # --- Perturbation Datasets ---
            print("\n--- Creating Perturbation Datasets ---")
            base_transforms = [transforms.Resize((224, 224), antialias=True)]
            tensor_and_norm = [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
            
            perturbations = {
                "gamma": transforms.Lambda(lambda img: F.adjust_gamma(img, gamma=1.7)),
                "contrast": transforms.Lambda(lambda img: F.adjust_contrast(img, contrast_factor=1.7)),
                "brightness": transforms.Lambda(lambda img: F.adjust_brightness(img, brightness_factor=1.5)),
                "sharpness": transforms.Lambda(lambda img: F.adjust_sharpness(img, sharpness_factor=2.5)),
                "blur": transforms.GaussianBlur(kernel_size=(7, 7), sigma=(1.5, 1.5)),
            }
            
            for perturb_name, perturb_op in perturbations.items():
                perturb_transform = transforms.Compose(base_transforms + [perturb_op] + tensor_and_norm)
                
                # Create perturbation datasets for both groups
                setattr(self, f'test_{self.group_a_value.lower()}_{perturb_name}_dataset',
                        PadChestDataset(self.test_df_a, self.image_dir, transform=perturb_transform))
                setattr(self, f'test_{self.group_b_value.lower()}_{perturb_name}_dataset',
                        PadChestDataset(self.test_df_b, self.image_dir, transform=perturb_transform))
                print(f"  Created: test_{self.group_a_value}_{perturb_name}, test_{self.group_b_value}_{perturb_name}")

            print("Creating weighted sampler for the training set (Group A)...")
            class_counts = self.train_df_a.pneumonia.value_counts().sort_index()
            num_samples = len(self.train_df_a)

            if len(class_counts) > 1:
                # More general weight calculation for multi-class scenarios
                class_weights_map = (num_samples / (len(class_counts) * class_counts)).to_dict()
                sample_weights = self.train_df_a['pneumonia'].map(class_weights_map).to_numpy()
                self.sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
            else:
                self.sampler = None  # No need for a sampler if there's only one class
  

    def _get_safe_dataloader(self, dataset, shuffle=False, sampler=None):
        if dataset is None or len(dataset) == 0:
            return None
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle if sampler is None else False,
            sampler=sampler, num_workers=self.num_workers, collate_fn=collate_fn_skip_none, 
            pin_memory=True, persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=4 if self.num_workers > 0 else None
        )
    


    def train_dataloader(self): return self._get_safe_dataloader(self.train_dataset, sampler=self.sampler)
    def val_dataloader(self): return self._get_safe_dataloader(self.val_dataset, shuffle=False)
    def ood_val_dataloader(self): return self._get_safe_dataloader(self.ood_val_dataset, shuffle=False)
    def test_dataloader_a(self): return self._get_safe_dataloader(self.test_a_dataset, shuffle=False)
    def test_dataloader_b(self): return self._get_safe_dataloader(self.test_b_dataset, shuffle=False)
    def cf_a_dataloader(self): return self._get_safe_dataloader(self.cf_test_a_dataset, shuffle=False)
    def cf_b_dataloader(self): return self._get_safe_dataloader(self.cf_test_b_dataset, shuffle=False)

    def get_all_test_dataloaders(self) -> dict:
        """
        Returns a dictionary of all test dataloaders for comprehensive stress testing.
        Call this after setup() to get IID, OOD, CF, and perturbation dataloaders.
        """
        loaders = {}
        
        # IID and OOD test loaders
        loaders[f'test_{self.group_a_value}'] = self.test_dataloader_a()
        loaders[f'test_{self.group_b_value}'] = self.test_dataloader_b()
        
        # Counterfactual loaders
        loaders[f'cf_test_{self.group_a_value}'] = self.cf_a_dataloader()
        loaders[f'cf_test_{self.group_b_value}'] = self.cf_b_dataloader()
        
        # Perturbation loaders
        perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
        for perturb in perturbations:
            for group in [self.group_a_value, self.group_b_value]:
                dataset_attr = f'test_{group.lower()}_{perturb}_dataset'
                if hasattr(self, dataset_attr):
                    loaders[f'test_{group}_{perturb}'] = self._get_safe_dataloader(
                        getattr(self, dataset_attr), shuffle=False
                    )
        
        # Filter out None loaders
        return {k: v for k, v in loaders.items() if v is not None}

    def setup_dual_shift(self, train_sex="M", train_scanner="Imaging", stratify_on=None):
        """
        Prepares data for dual shift scenario: training on intersection of sex AND scanner.
        
        Creates:
        - ID test set: (train_sex, train_scanner)
        - OOD test set: (other_sex, other_scanner) - dual shift
        
        Args:
            train_sex (str): Sex to train on ("M" or "F")
            train_scanner (str): Scanner to train on ("Imaging" or "Phillips")
            stratify_on (list): Variables to stratify matching on. Default: ["label", "age"]
        """
        self.train_sex = train_sex
        self.train_scanner = train_scanner
        self.other_sex = "F" if train_sex == "M" else "M"
        self.other_scanner = "Phillips" if train_scanner == "Imaging" else "Imaging"
        
        # Store for later reference
        self.group_a_value = f"{train_sex}_{train_scanner}"
        self.group_b_value = f"{self.other_sex}_{self.other_scanner}"
        
        # Default stratification for dual shift (can't stratify on sex since we're splitting on it)
        if stratify_on is None:
            stratify_on = ["label", "age"]
        self.stratify_on = [s.lower() for s in stratify_on]
        
        master_df = prepare_padchest_csv(self.csv_file)
        print("="*60)
        print("DUAL SHIFT SETUP")
        print("="*60)
        print(f"Training domain (ID): Sex={train_sex}, Scanner={train_scanner}")
        print(f"OOD domain: Sex={self.other_sex}, Scanner={self.other_scanner}")
        print("="*60)
        
        # Patient-aware split
        unique_patient_ids = master_df.PatientID.unique()
        train_val_ids, test_ids = train_test_split(unique_patient_ids, test_size=0.20, random_state=33)
        train_ids, val_ids = train_test_split(train_val_ids, test_size=0.10, random_state=33)
        
        train_df = master_df[master_df.PatientID.isin(train_ids)]
        val_df = master_df[master_df.PatientID.isin(val_ids)]
        test_df = master_df[master_df.PatientID.isin(test_ids)]
        
        # Filter training on BOTH attributes
        self.train_df = train_df[
            (train_df['Sex'] == train_sex) & 
            (train_df['ScannerType'] == train_scanner)
        ]
        
        # Validation: same domain as training (ID)
        self.val_df = val_df[
            (val_df['Sex'] == train_sex) & 
            (val_df['ScannerType'] == train_scanner)
        ]
        
        # OOD Validation: dual shift domain
        self.ood_val_df = val_df[
            (val_df['Sex'] == self.other_sex) & 
            (val_df['ScannerType'] == self.other_scanner)
        ]
        
        print(f"\nTraining samples (ID: {train_sex}, {train_scanner}): {len(self.train_df)}")
        print(f"Validation samples (ID): {len(self.val_df)}")
        print(f"OOD Validation samples: {len(self.ood_val_df)}")
        
        # Create ID and OOD test sets
        self.test_df_id = test_df[
            (test_df['Sex'] == train_sex) & 
            (test_df['ScannerType'] == train_scanner)
        ].copy()
        
        self.test_df_ood = test_df[
            (test_df['Sex'] == self.other_sex) & 
            (test_df['ScannerType'] == self.other_scanner)
        ].copy()
        
        print(f"\nTest ID ({train_sex}, {train_scanner}): {len(self.test_df_id)}")
        print(f"Test OOD ({self.other_sex}, {self.other_scanner}): {len(self.test_df_ood)}")
        
        # Stratified matching: match OOD to ID distribution
        if len(self.stratify_on) > 0:
            print(f"\n--- Stratified Matching OOD to ID on ({', '.join(self.stratify_on)}) ---")
            
            # Build strata
            strata_vars = []
            if "label" in self.stratify_on:
                strata_vars.append('pneumonia')
            if "age" in self.stratify_on:
                strata_vars.append('AgeBin')
            
            def build_strata(df, vars_list):
                strata = df[vars_list[0]].astype(str)
                for var in vars_list[1:]:
                    strata = strata + '_' + df[var].astype(str)
                return strata
            
            self.test_df_id['strata'] = build_strata(self.test_df_id, strata_vars)
            self.test_df_ood['strata'] = build_strata(self.test_df_ood, strata_vars)
            
            strata_dist = self.test_df_id['strata'].value_counts(normalize=True)
            strata_counts = self.test_df_ood['strata'].value_counts()
            
            ratios = []
            for stratum, target_prop in strata_dist.items():
                if target_prop > 0:
                    available = strata_counts.get(stratum, 0)
                    if available > 0:
                        ratios.append(available / target_prop)
            
            if ratios:
                new_size = min(ratios)
                matched_dfs = []
                for stratum, target_prop in strata_dist.items():
                    n_sample = int(new_size * target_prop)
                    df_stratum = self.test_df_ood[self.test_df_ood['strata'] == stratum]
                    if n_sample > 0 and len(df_stratum) > 0:
                        matched_dfs.append(df_stratum.sample(n=min(n_sample, len(df_stratum)), random_state=33))
                
                if matched_dfs:
                    self.test_df_ood = pd.concat(matched_dfs).sample(frac=1, random_state=33).reset_index(drop=True)
                    print(f"  OOD after matching: {len(self.test_df_ood)} samples")
        
        # --- Create Datasets ---
        print("\n--- Creating Datasets ---")
        
        # Training and validation
        self.train_dataset = PadChestDataset(self.train_df, self.image_dir, self.transforms['train'])
        self.val_dataset = PadChestDataset(self.val_df, self.image_dir, self.transforms['val'])
        self.ood_val_dataset = PadChestDataset(self.ood_val_df, self.image_dir, self.transforms['val'])
        
        # Test datasets: ID and OOD
        self.test_id_dataset = PadChestDataset(self.test_df_id, self.image_dir, self.transforms['val'])
        self.test_ood_dataset = PadChestDataset(self.test_df_ood, self.image_dir, self.transforms['val'])
        print(f"  test_ID: {len(self.test_df_id)} samples")
        print(f"  test_OOD: {len(self.test_df_ood)} samples")
        
        # Counterfactual datasets - dual CF (both scanner and sex)
        print("\n--- Creating Counterfactual Datasets ---")
        self.cf_test_id_dataset = PadChestDataset(
            self.test_df_id, self.image_dir, self.transforms['val'],
            use_scanner_counterfactuals=True, use_sex_counterfactuals=True
        )
        self.cf_test_ood_dataset = PadChestDataset(
            self.test_df_ood, self.image_dir, self.transforms['val'],
            use_scanner_counterfactuals=True, use_sex_counterfactuals=True
        )
        print(f"  cf_test_ID (dual CF): {len(self.test_df_id)} samples")
        print(f"  cf_test_OOD (dual CF): {len(self.test_df_ood)} samples")
        
        # Perturbation datasets (on ID test set)
        print("\n--- Creating Perturbation Datasets ---")
        base_transforms_list = [transforms.Resize((224, 224), antialias=True)]
        tensor_and_norm = [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        
        perturbations = {
            "gamma": transforms.Lambda(lambda img: F.adjust_gamma(img, gamma=1.7)),
            "contrast": transforms.Lambda(lambda img: F.adjust_contrast(img, contrast_factor=1.7)),
            "brightness": transforms.Lambda(lambda img: F.adjust_brightness(img, brightness_factor=1.5)),
            "sharpness": transforms.Lambda(lambda img: F.adjust_sharpness(img, sharpness_factor=2.5)),
            "blur": transforms.GaussianBlur(kernel_size=(7, 7), sigma=(1.5, 1.5)),
        }
        
        self.perturb_datasets = {}
        for perturb_name, perturb_op in perturbations.items():
            perturb_transform = transforms.Compose(base_transforms_list + [perturb_op] + tensor_and_norm)
            self.perturb_datasets[perturb_name] = PadChestDataset(
                self.test_df_id, self.image_dir, transform=perturb_transform
            )
        print(f"  Created perturbations for ID: {list(perturbations.keys())}")
        
        # Weighted sampler for training
        print("\nCreating weighted sampler for training...")
        class_counts = self.train_df.pneumonia.value_counts().sort_index()
        num_samples = len(self.train_df)
        if len(class_counts) > 1:
            class_weights_map = (num_samples / (len(class_counts) * class_counts)).to_dict()
            sample_weights = self.train_df['pneumonia'].map(class_weights_map).to_numpy()
            self.sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        else:
            self.sampler = None
        
        print("\n" + "="*60)
        print("DUAL SHIFT SETUP COMPLETE")
        print("="*60)

    def test_dataloader_id(self):
        return self._get_safe_dataloader(self.test_id_dataset, shuffle=False)
    
    def test_dataloader_ood(self):
        return self._get_safe_dataloader(self.test_ood_dataset, shuffle=False)
    
    def cf_dataloader_id(self):
        return self._get_safe_dataloader(self.cf_test_id_dataset, shuffle=False)
    
    def cf_dataloader_ood(self):
        return self._get_safe_dataloader(self.cf_test_ood_dataset, shuffle=False)

    def get_dual_shift_dataloaders(self) -> dict:
        """Returns all dataloaders for dual shift evaluation."""
        loaders = {
            'test_ID': self.test_dataloader_id(),
            'test_OOD': self.test_dataloader_ood(),
            'cf_test_ID': self.cf_dataloader_id(),
            'cf_test_OOD': self.cf_dataloader_ood(),
        }
        
        # Perturbation loaders
        for perturb_name, dataset in self.perturb_datasets.items():
            loaders[f'test_ID_{perturb_name}'] = self._get_safe_dataloader(dataset, shuffle=False)
        
        return {k: v for k, v in loaders.items() if v is not None}

# --- Global mappings for EMBED scanner model / tissue density ---
modelname_map = {
    "Selenia Dimensions": 0, "Senographe Pristina": 1,
    "Senograph 2000D ADS_17.4.5": 2, "Senograph 2000D ADS_17.5": 2,
    "Lorad Selenia": 3, "Clearview CSm": 4,
    "Senographe Essential VERSION ADS_53.40": 5, "Senographe Essential VERSION ADS_54.10": 5
}
# Tissue density: old format was A/B/C/D, new format is numeric 1/2/3/4 (5 is unknown)
tissue_maps = {"A": 0, "B": 1, "C": 2, "D": 3, 1: 0, 2: 1, 3: 2, 4: 3, 1.0: 0, 2.0: 1, 3.0: 2, 4.0: 3}

# --- 1. [CORRECTED] Data Preparation Function ---
def prepare_embed_csv(csv_file, image_root_dir):
    """
    Loads and prepares the master EMBED DataFrame, replicating the logic from the example.
    """
    print("Loading and preparing the master DataFrame...")
    df = pd.read_csv(csv_file)

    image_root = Path(image_root_dir)
    
    # Check if paths already include cohort (new CSV format) or need lookup (old format)
    sample_path = str(df["image_path"].iloc[0]) if len(df) > 0 else ""
    if sample_path.startswith("cohort_"):
        # New CSV format: paths already include cohort_X/patient_id/study/series
        print("Detected new CSV format with cohort in paths")
        df["image_path"] = df["image_path"].apply(lambda x: image_root / str(x))
    else:
        # Old CSV format: need to build cohort lookup
        print("Building cohort lookup table from directory structure...")
        cohort_lookup = {}
        for cohort in ["cohort_1", "cohort_2"]:
            cohort_path = image_root / cohort
            if cohort_path.exists():
                for patient_dir in cohort_path.iterdir():
                    if patient_dir.is_dir():
                        cohort_lookup[patient_dir.name] = cohort
        print(f"Built cohort lookup with {len(cohort_lookup)} patient mappings")

        def build_image_path(rel_path):
            """Build full image path using cohort lookup."""
            rel_path_str = str(rel_path)
            patient_id = rel_path_str.split('/')[0]
            cohort = cohort_lookup.get(patient_id)
            if cohort:
                return image_root / cohort / rel_path_str
            else:
                return image_root / rel_path_str

        df["image_path"] = df["image_path"].apply(build_image_path)
    df["scanner_model"] = df.ManufacturerModelName.apply(lambda x: modelname_map.get(x, -1))
    df["tissue_density"] = df.tissueden.apply(lambda x: tissue_maps.get(x, -1))
    df['view_position'] = df.ViewPosition.apply(lambda x: 0 if x == 'MLO' else 1)

    # [FIX] Added 'age_at_study' to match the reference code's dropna call exactly
    df = df.dropna(
        subset=[
            "tissueden",
            "scanner_model",
            "view_position",
            "image_path",
        ]
    )
    df.rename(columns={"empi_anon_x": "PatientID", "empi_anon": "PatientID"}, inplace=True, errors='ignore')
    
    df = df[df.FinalImageType == "2D"].copy()
    
    # Remove samples with unknown tissue density (-1)
    df = df[df["tissue_density"] >= 0].copy()
    
    # Add age binning for stratification
    if "age_at_study" in df.columns:
        df["AgeBin"] = pd.cut(
            df["age_at_study"], 
            bins=[0, 40, 50, 60, 70, 120], 
            labels=["<40", "40-50", "50-60", "60-70", "70+"]
        )
        df["AgeBin"] = df["AgeBin"].cat.add_categories(["unknown"]).fillna("unknown")
    else:
        df["AgeBin"] = "unknown"

    print("Master DataFrame prepared.")
    return df

# --- 2. MammographyDataset (No changes needed here) ---
class MammographyDataset(Dataset):
    def __init__(self, df, image_root_dir, transform=None, counterfactual_scanner: int = None):
        self.df = df
        self.image_root_dir = Path(image_root_dir)
        self.transform = transform
        self.use_scanner_counterfactuals = (counterfactual_scanner is not None)
        self.counterfactual_scanner = counterfactual_scanner
        self.counterfactual_dir = Path(CF_IMAGES_DIR) / "EMBED" / "scanner"
        
        self.image_paths = df["image_path"].values
        self.patient_ids = df["PatientID"].values
        self.scanners = df["scanner_model"].values
        self.tissue_density_labels = df["tissue_density"].values
        self.scanner_labels = df["scanner_model"].values

    def __len__(self):
        return len(self.df)

    def _read_image(self, idx):
        import cv2  # Lazy import to avoid requiring cv2 when not using EmbedDataset
        original_path = Path(self.image_paths[idx])
        if self.use_scanner_counterfactuals:
            # Counterfactuals are written by causal_models/save_embed_scanner_cf.py as
            #   CF_IMAGES_DIR/EMBED/scanner/{relative_path_without_ext}_s{scanner}.png
            # where relative_path is the image path relative to the EMBED image root.
            rel = original_path.relative_to(self.image_root_dir)
            rel_no_ext = rel.with_suffix("")
            image_path = self.counterfactual_dir / f"{rel_no_ext}_s{self.counterfactual_scanner}.png"
        else:
            image_path = original_path

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = io.imread(str(image_path), as_gray=True)

        thresh = cv2.threshold(image, 5, 255, cv2.THRESH_BINARY)[1]
        nb_components, output, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=4)
        if nb_components > 1:
            max_label, _ = max([(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, nb_components)], key=lambda x: x[1])
            mask = (output == max_label).astype(np.uint8)
            img_array = (image * mask)
        else:
            img_array = image
        
        max_val = img_array.max()
        if max_val > 0:
            img_array = img_array / max_val
            
        pil_image = Image.fromarray((img_array * 255).astype(np.uint8))
        return pil_image.convert("RGB")

    def __getitem__(self, idx):
        try:
            label = getattr(self, f"{self.target_label}_labels")[idx]
            image = self._read_image(idx)
        except Exception as e:
            image_path = self.image_paths[idx]
            print(f"\nFATAL: Could not load image {image_path}. Error: {e}. Skipping.", flush=True)
            log_broken_image(image_path)
            return None
        
        image_tensor = self.transform(image) if self.transform else image
        
        sample = {
            'x': image_tensor,
            'y': torch.tensor(label, dtype=torch.long),
            'scanner': self.scanners[idx],
            'patient_id': self.patient_ids[idx]
        }
        return sample

# --- 3. [CORRECTED] DataModule ---
class EmbedDataModule:
    def __init__(self, csv_file, image_dir, batch_size, transforms, num_workers=6):
        self.csv_file = csv_file
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.transforms = transforms
        self.num_workers = num_workers
        self.master_df = None

    def _get_data_splits(self, master_df, target_label):
        """
        [FIXED] This method now correctly replicates the patient splitting logic.
        """
        print("Performing patient-aware splits exactly as in reference code...")

        #patient_labels = master_df.groupby("PatientID")[target_label].first()
        y = (
                master_df.groupby("PatientID")["tissueden"]
                .unique()
                .apply(lambda x: x[0])
                .values
            )
        # [FIX] Correctly split into a 75% training set and a 25% val/test set.
        train_ids, val_test_ids = train_test_split(
            master_df.PatientID.unique(),
            test_size=0.25,
            random_state=33,
            stratify=y
        )
        
        # [FIX] Now correctly split the 25% set into val and test.
        val_ids = val_test_ids[:600]
        test_ids = val_test_ids[600:]

        # This print statement will now work correctly.
        print(f"N patients train: {len(train_ids)}, val: {len(val_ids)}, test: {len(test_ids)}")


        print("train n images" + str(len(master_df.loc[master_df.PatientID.isin(train_ids)])))
        print("test" + str(len(master_df.loc[master_df.PatientID.isin(test_ids)])))
        print("val" + str(len(master_df.loc[master_df.PatientID.isin(val_ids)])))
        print("Scanner in complete df")


        train_df = master_df[master_df.PatientID.isin(train_ids)]
        val_df = master_df[master_df.PatientID.isin(val_ids)]
        test_df = master_df[master_df.PatientID.isin(test_ids)]
        print(f"Actual image_counts: train {len(train_df)} val {len(val_df)} test {len(test_df)}")
        return {"train": train_df, "val": val_df, "test": test_df}

    def setup(self, N_SAMPLES=5000, stratify_on=None, stratify_per_scanner=None):
            self.target_label = "tissue_density"
            self.split_on = "scanner_model"
            self.group_a_value = 0 # Base scanner
            
            # Stratification options: "label" (tissue density), "age" (age bins)
            if stratify_on is None:
                stratify_on = ["label"]  # Default: only match on label
            self.stratify_on = [s.lower() for s in stratify_on]
            
            # Per-scanner stratification overrides (dict: scanner_id -> list of vars)
            self.stratify_per_scanner = {}
            if stratify_per_scanner:
                for k, v in stratify_per_scanner.items():
                    self.stratify_per_scanner[int(k)] = [s.lower() for s in v]

            master_df_raw = prepare_embed_csv(self.csv_file, self.image_dir)
            master_df = master_df_raw[master_df_raw["scanner_model"] != 5].copy()
            
            split_dfs = self._get_data_splits(master_df, self.target_label)
            train_df, val_df, test_df = split_dfs['train'], split_dfs['val'], split_dfs['test']

            # Create base training and validation sets
            self.train_df_a = train_df[train_df[self.split_on] == self.group_a_value]
            self.val_df_a = val_df[val_df[self.split_on] == self.group_a_value]

            # --- Base Test Set Creation ---
            # The full, unmodified Test Set A before any sampling
            initial_test_df_a = test_df[test_df[self.split_on] == self.group_a_value]
            print(f"\nInitial Test A size: {len(initial_test_df_a)}")
            print("Initial Test A distribution:")
            print(initial_test_df_a[self.target_label].value_counts(normalize=True).sort_index())
            print("-" * 40)
            
            # --- Load CF image list FIRST to create matched sets ---
            cf_base_dir = Path(CF_IMAGES_DIR) / "EMBED" / "scanner"
            cache_file = cf_base_dir / "cf_image_cache.pkl"
            
            import pickle
            if cache_file.exists():
                print("\n[INFO] Loading CF image list from cache...")
                with open(cache_file, 'rb') as f:
                    available_cf_images = pickle.load(f)
            else:
                print("\n[INFO] Building CF image list (first run, will cache)...")
                available_cf_images = set()
                cf_scanner_dir = cf_base_dir / "2"
                if cf_scanner_dir.exists():
                    import os
                    for patient_id, _, files in os.walk(cf_scanner_dir):
                        patient_id = os.path.basename(patient_id)
                        for f in files:
                            if f.endswith('.png'):
                                available_cf_images.add((patient_id, f))
                with open(cache_file, 'wb') as f:
                    pickle.dump(available_cf_images, f)
            print(f"[INFO] Found {len(available_cf_images)} counterfactual images available")
            
            # Filter test set to only images with CFs (for matched sets)
            patient_ids = initial_test_df_a['PatientID'].astype(str)
            filenames = initial_test_df_a['image_path'].apply(lambda x: Path(x).name)
            cf_mask = [(pid, fname) in available_cf_images for pid, fname in zip(patient_ids, filenames)]
            test_df_with_cf = initial_test_df_a[cf_mask].copy()
            
            # Sample to N_SAMPLES for the matched test set
            self.test_df_a = test_df_with_cf.sample(n=min(N_SAMPLES, len(test_df_with_cf)), random_state=33)
            print(f"[INFO] Matched test set: {len(self.test_df_a)} images from {self.test_df_a['PatientID'].nunique()} patients")
            print(self.test_df_a[self.target_label].value_counts(normalize=True).sort_index())

            # --- Create all Dataset instances ---
            self.train_dataset = self._create_dataset(self.train_df_a, 'train')
            self.val_dataset = self._create_dataset(self.val_df_a, 'val')

            # Base Test Set (same images as CF sets - matched!)
            self.test_a_dataset = self._create_dataset(self.test_df_a, 'val')
            
            # --- Create Stress Test Datasets (on matched set) ---
            print("\n" + "="*20 + " CREATING STRESS TEST SETS " + "="*20)

            stress_tests = {
                "gamma": transforms.Lambda(lambda img: F.adjust_gamma(img, gamma=1.7)),
                "contrast": transforms.Lambda(lambda img: F.adjust_contrast(img, contrast_factor=1.7)),
                "brightness": transforms.Lambda(lambda img: F.adjust_brightness(img, brightness_factor=1.5)),
                "sharpness": transforms.Lambda(lambda img: F.adjust_sharpness(img, sharpness_factor=2.5)),
                "blur": transforms.GaussianBlur(kernel_size=(7, 7), sigma=(1.5, 1.5)),
            }

            for name, augmentation in stress_tests.items():
                print(f"Creating stress test dataset for: {name}")
                stress_transform = transforms.Compose([augmentation] + self.transforms['val'].transforms)
                dataset = MammographyDataset(df=self.test_df_a, image_root_dir=self.image_dir, transform=stress_transform)
                dataset.target_label = self.target_label
                setattr(self, f'test_a_{name}_dataset', dataset)
            print("-" * 60)

            # --- Create Counterfactual Datasets (same images as test_ID - matched!) ---
            print("\n" + "="*20 + " CREATING COUNTERFACTUAL SETS " + "="*20)
            cf_scanners = [2, 3, 4]
            for scanner_id in cf_scanners:
                dataset = self._create_dataset(self.test_df_a, 'val', counterfactual_scanner=scanner_id)
                setattr(self, f'cf_a_s{scanner_id}_dataset', dataset)
                print(f"Created cf_ID_s{scanner_id} with {len(self.test_df_a)} images")

            # --- Create OOD Real Scanner Datasets (distribution-matched) ---
            print("\n" + "="*20 + " CREATING OOD REAL SCANNER SETS " + "="*20)

            # Define the scanners that form the 'real world' test sets (Group B)
            real_scanners = [2, 3, 4]

            # --- Print distribution of the reference set (Test A) ---
            print("\nDistribution in reference test_a set (scanner 0):")
            print(self.test_df_a[self.target_label].value_counts(normalize=True).sort_index())
            print("-" * 60)

            # --- Create and print distribution of the combined 'real world' set (Test B) ---
            test_df_b = test_df[test_df[self.split_on].isin(real_scanners)]
            print("Distribution in combined test_b set (scanners 2, 3, 4):")
            if not test_df_b.empty:
                print(test_df_b[self.target_label].value_counts(normalize=True).sort_index())
            else:
                print("No data available for scanners 2, 3, 4 in the test set.")
            print("-" * 60)

            # --- Undersample each real scanner's test data to match test_a's distribution ---
            # Get the target distribution from our reference test set A
            
            # Create strata column by combining stratification variables
            def build_strata(df, vars):
                if len(vars) == 1:
                    return df[vars[0]].astype(str)
                return df[vars].astype(str).agg('_'.join, axis=1)
            
            def get_strata_vars(scanner_id):
                """Get stratification variables for a scanner (per-scanner or default)."""
                if scanner_id in self.stratify_per_scanner:
                    strat = self.stratify_per_scanner[scanner_id]
                else:
                    strat = self.stratify_on
                
                vars = []
                if "label" in strat:
                    vars.append(self.target_label)
                if "age" in strat:
                    vars.append("AgeBin")
                
                if len(vars) == 0:
                    vars = [self.target_label]  # Default
                return vars

            for scanner_id in real_scanners:
                print(f"\nProcessing scanner {scanner_id}...")
                
                # Get stratification for this specific scanner
                strata_vars = get_strata_vars(scanner_id)
                print(f"Stratifying on: {strata_vars}")
                
                # Build strata for test_df_a with this scanner's stratification
                self.test_df_a['strata'] = build_strata(self.test_df_a, strata_vars)
                target_dist = self.test_df_a['strata'].value_counts(normalize=True)
                print(f"Number of strata: {len(target_dist)}")
                
                # Isolate the real test data for the current scanner
                test_real_data_scanner = test_df[test_df[self.split_on] == scanner_id].copy()

                if test_real_data_scanner.empty:
                    print(f"No test data for scanner {scanner_id}. Skipping.")
                    # Create empty placeholders to avoid attribute errors later
                    setattr(self, f'test_real_data_s{scanner_id}_df', pd.DataFrame())
                    dataset = None
                else:
                    # Build strata column for this scanner's data
                    test_real_data_scanner['strata'] = build_strata(test_real_data_scanner, strata_vars)
                    
                    print(f"Original distribution for scanner {scanner_id} (size: {len(test_real_data_scanner)}):")
                    original_counts = test_real_data_scanner['strata'].value_counts()
                    print(f"Strata counts: {len(original_counts)} unique strata")

                    # --- Undersampling Logic ---
                    # Match on strata (which may include label, age, or both)
                    valid_strata = [s for s in target_dist.index]
                    target_dist_valid = target_dist[valid_strata]
                    # Renormalize to sum to 1
                    if target_dist_valid.sum() > 0:
                        target_dist_valid = target_dist_valid / target_dist_valid.sum()
                    
                    ratios = []
                    for stratum in valid_strata:
                        target_prop = target_dist_valid.get(stratum, 0)
                        if target_prop > 0:
                            original_count = original_counts.get(stratum, 0)
                            if original_count == 0:
                                continue  # Skip missing strata
                            ratios.append(original_count / target_prop)

                    total_new_samples = min(ratios) if ratios else 0
                    
                    resampled_dfs = []
                    if total_new_samples > 0:
                        for stratum in valid_strata:
                            target_prop = target_dist_valid.get(stratum, 0)
                            n_samples = int(round(target_prop * total_new_samples))
                            class_df = test_real_data_scanner[test_real_data_scanner['strata'] == stratum]
                            
                            if n_samples > 0 and not class_df.empty:
                                resampled_dfs.append(class_df.sample(
                                    n=min(n_samples, len(class_df)), 
                                    random_state=33
                                ))

                    if resampled_dfs:
                        undersampled_df = pd.concat(resampled_dfs).sample(frac=1, random_state=33).reset_index(drop=True)
                    else:
                        undersampled_df = pd.DataFrame(columns=test_real_data_scanner.columns)

                    print(f"\nNew distribution for scanner {scanner_id} after undersampling:")
                    print(f"New size: {len(undersampled_df)}")
                    if not undersampled_df.empty:
                        print(undersampled_df[self.target_label].value_counts(normalize=True).sort_index())
                    else:
                        print("Empty dataframe created as matching was not possible.")
                    print("-" * 60)

                    # --- Create and store the new dataset ---
                    setattr(self, f'test_real_data_s{scanner_id}_df', undersampled_df)
                    dataset = self._create_dataset(undersampled_df, 'val')
                
                # Store the dataset, which will be used by the dataloader methods below
                setattr(self, f'test_real_data_s{scanner_id}_dataset', dataset)

            # Create weighted sampler for the training set
            class_counts = self.train_df_a[self.target_label].value_counts()
            if len(class_counts) > 1:
                num_samples = len(self.train_df_a)
                class_weights = num_samples / (len(class_counts) * class_counts)
                sample_weights = self.train_df_a[self.target_label].map(class_weights.to_dict()).to_numpy()
                self.sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
            else:
                self.sampler = None
        
    def _create_dataset(self, df, transform_key, counterfactual_scanner: int = None):
        if df is None or df.empty: return None
        dataset = MammographyDataset(df, self.image_dir, self.transforms[transform_key], counterfactual_scanner)
        dataset.target_label = self.target_label
        return dataset
        
    def _get_safe_dataloader(self, dataset, shuffle=False, sampler=None):
        if dataset is None: return None
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle if sampler is None else False, sampler=sampler, num_workers=self.num_workers, pin_memory=True)

    def get_all_test_dataloaders(self):
        """
        Returns a dictionary of all test dataloaders for stress testing.
        Similar interface to PadChestDataModule.get_all_test_dataloaders().
        """
        loaders = {}
        
        # Counterfactual datasets first (to test CF loading early)
        cf_scanners = [2, 3, 4]
        for scanner_id in cf_scanners:
            dataset_attr = f'cf_a_s{scanner_id}_dataset'
            if hasattr(self, dataset_attr) and getattr(self, dataset_attr) is not None:
                loaders[f'cf_ID_s{scanner_id}'] = self._get_safe_dataloader(
                    getattr(self, dataset_attr), shuffle=False
                )
        
        # Base test set (ID)
        loaders['test_ID'] = self._get_safe_dataloader(self.test_a_dataset, shuffle=False)
        
        # Perturbation datasets
        perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
        for perturb in perturbations:
            dataset_attr = f'test_a_{perturb}_dataset'
            if hasattr(self, dataset_attr) and getattr(self, dataset_attr) is not None:
                loaders[f'test_ID_{perturb}'] = self._get_safe_dataloader(
                    getattr(self, dataset_attr), shuffle=False
                )
        
        # Real OOD scanner datasets
        for scanner_id in cf_scanners:
            dataset_attr = f'test_real_data_s{scanner_id}_dataset'
            if hasattr(self, dataset_attr) and getattr(self, dataset_attr) is not None:
                loaders[f'test_OOD_s{scanner_id}'] = self._get_safe_dataloader(
                    getattr(self, dataset_attr), shuffle=False
                )
        
        # Filter out None loaders
        return {k: v for k, v in loaders.items() if v is not None}

    # --- Dataloader Methods ---
    def train_dataloader(self): return self._get_safe_dataloader(self.train_dataset, sampler=self.sampler)
    def val_dataloader(self): return self._get_safe_dataloader(self.val_dataset, shuffle=False)
    
    def test_dataloader_a_gamma(self): return self._get_safe_dataloader(self.test_a_gamma_dataset, shuffle=False)
    def test_dataloader_a_contrast(self): return self._get_safe_dataloader(self.test_a_contrast_dataset, shuffle=False)
    def test_dataloader_a_brightness(self): return self._get_safe_dataloader(self.test_a_brightness_dataset, shuffle=False)
    def test_dataloader_a_sharpness(self): return self._get_safe_dataloader(self.test_a_sharpness_dataset, shuffle=False)
    def test_dataloader_a_blur(self): return self._get_safe_dataloader(self.test_a_blur_dataset, shuffle=False)


    # Base Test Dataloaders
    def test_dataloader_a(self): return self._get_safe_dataloader(self.test_a_dataset, shuffle=False)
    
    # Counterfactual Dataloaders for Main Test Set A
    def cf_dataloader_a_s2(self): return self._get_safe_dataloader(self.cf_a_s2_dataset, shuffle=False)
    def cf_dataloader_a_s3(self): return self._get_safe_dataloader(self.cf_a_s3_dataset, shuffle=False)
    def cf_dataloader_a_s4(self): return self._get_safe_dataloader(self.cf_a_s4_dataset, shuffle=False)
   
    # Real OOD Scanner Dataloaders
    def test_dataloader_real_s2(self): return self._get_safe_dataloader(self.test_real_data_s2_dataset, shuffle=False)
    def test_dataloader_real_s3(self): return self._get_safe_dataloader(self.test_real_data_s3_dataset, shuffle=False)
    def test_dataloader_real_s4(self): return self._get_safe_dataloader(self.test_real_data_s4_dataset, shuffle=False)
