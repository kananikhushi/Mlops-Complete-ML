import os
import logging
import pandas as pd

from sklearn.preprocessing import LabelEncoder

from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords

import string
import nltk


# =========================
# Download NLTK Resources
# =========================

nltk.download('stopwords')
nltk.download('punkt')


# =========================
# Logging Configuration
# =========================

log_dir = "logs"

os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("data_preprocessing")

logger.setLevel(logging.DEBUG)

# Console Handler
console_handler = logging.StreamHandler()

console_handler.setLevel(logging.DEBUG)

# File Handler
log_file_path = os.path.join(
    log_dir,
    'data_preprocessing.log'
)

file_handler = logging.FileHandler(log_file_path)

file_handler.setLevel(logging.DEBUG)

# Formatter
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

console_handler.setFormatter(formatter)

file_handler.setFormatter(formatter)

# Avoid Duplicate Logs
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# =========================
# Text Transformation
# =========================

def transform_text(text):
    """
    Transform text by:
    1. Lowercase conversion
    2. Tokenization
    3. Removing special characters
    4. Removing stopwords
    5. Stemming
    """

    ps = PorterStemmer()

    # Convert to lowercase
    text = text.lower()

    # Tokenize text
    text = nltk.word_tokenize(text)

    # Keep only alphanumeric words
    text = [
        word for word in text
        if word.isalnum()
    ]

    # Remove stopwords and punctuation
    text = [
        word for word in text
        if word not in stopwords.words('english')
        and word not in string.punctuation
    ]

    # Stemming
    text = [
        ps.stem(word)
        for word in text
    ]

    return " ".join(text)


# =========================
# Data Preprocessing
# =========================

def preprocess_df(
    df,
    text_column='text',
    target_column='target'
):
    """
    Preprocess dataframe by:
    1. Encoding target column
    2. Removing duplicates
    3. Transforming text column
    """

    try:

        logger.debug(
            "Starting preprocessing of dataframe"
        )

        # Label Encoding
        encoder = LabelEncoder()

        df[target_column] = encoder.fit_transform(
            df[target_column]
        )

        logger.debug(
            "Target column encoded successfully"
        )

        # Remove Duplicates
        df = df.drop_duplicates(
            keep='first'
        )

        logger.debug(
            "Duplicates removed successfully"
        )

        # Transform Text
        df.loc[:, text_column] = df[text_column].apply(
            transform_text
        )

        logger.debug(
            "Text column transformed successfully"
        )

        return df

    except KeyError as e:

        logger.error(
            "Key error occurred: %s",
            str(e)
        )

        raise

    except Exception as e:

        logger.error(
            "An error occurred: %s",
            str(e)
        )

        raise


# =========================
# Main Function
# =========================

def main(
    text_column='text',
    target_column='target'
):
    """
    Main function to:
    1. Load train and test data
    2. Preprocess data
    3. Save processed data
    """

    try:

        # Load Data
        train_data = pd.read_csv(
            './data/raw/train.csv'
        )

        test_data = pd.read_csv(
            './data/raw/test.csv'
        )

        logger.debug(
            "Data loaded successfully"
        )

        # Preprocess Train Data
        train_processed_data = preprocess_df(
            train_data,
            text_column,
            target_column
        )

        # Preprocess Test Data
        test_processed_data = preprocess_df(
            test_data,
            text_column,
            target_column
        )

        # Create Interim Folder
        data_path = os.path.join(
            "./data",
            'interim'
        )

        os.makedirs(
            data_path,
            exist_ok=True
        )

        # Save Processed Train Data
        train_processed_data.to_csv(
            os.path.join(
                data_path,
                'train_processed.csv'
            ),
            index=False
        )

        # Save Processed Test Data
        test_processed_data.to_csv(
            os.path.join(
                data_path,
                'test_processed.csv'
            ),
            index=False
        )

        logger.info(
            "Preprocessed data saved successfully at %s",
            data_path
        )

    except FileNotFoundError as e:

        logger.error(
            "File not found: %s",
            str(e)
        )

    except pd.errors.EmptyDataError as e:

        logger.error(
            "Empty data error: %s",
            str(e)
        )

    except Exception as e:

        logger.error(
            "An unexpected error occurred: %s",
            str(e)
        )

        print(f"An error occurred: {e}")


# =========================
# Driver Code
# =========================

if __name__ == "__main__":
    main()