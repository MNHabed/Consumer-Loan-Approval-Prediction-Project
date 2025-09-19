# Load necessary libraries for data manipulation and plotting
library(tidyverse)     # For data manipulation and visualization
library(caret)         # For model evaluation
library(rpart)         # For building decision trees
library(rpart.plot)    # For visualizing decision trees
library(ipred)         # For improved decision trees and related models

# Load the dataset and exclude specific columns (1st and 36th columns)
loan <- read.csv("/Users/navr/Desktop/Advanced Data Analytics/archive/Outliers_Project/Final R/Loan.csv", 
                 stringsAsFactors = TRUE)[, c(-1, -36)]

# Filter the dataset for rows where 'LoanPurpose' is 'Auto'
loan <- loan |> filter(loan$LoanPurpose == "Auto")

# Remove the 18th column from the filtered dataset
loan <- loan[, -18]

# Display the first few rows of the filtered dataset
head(loan)

# Display the structure and summary of the dataset
str(loan)
summary(loan)

# Convert relevant columns to factors (categorical variables)
loan$LoanApproved <- as.factor(loan$LoanApproved)
loan$BankruptcyHistory <- as.factor(loan$BankruptcyHistory)
loan$PreviousLoanDefaults <- as.factor(loan$PreviousLoanDefaults)

# Display the structure and summary of the dataset again after conversion
str(loan)
summary(loan)

# Group by 'LoanApproved' and calculate the class distribution (counts and percentages)
classes_breakdown = loan |> group_by(LoanApproved) |> 
  summarise(count = n()) |> 
  mutate(percentage = count / sum(count) * 100)

# Print the class breakdown
print(classes_breakdown)

# Set a seed for reproducibility in random operations
set.seed(123)

# Calculate the total number of observations
total_obs <- dim(loan)[1]

# Set the training dataset size to 70% of the total observations
train_size <- floor(0.70 * total_obs)

# Randomly sample 70% of the data for training
loan_train <- sample_n(loan, train_size)

# Create a test dataset with the remaining 30% of the data
loan_test <- anti_join(loan, loan_train)

# Print the dimensions of the training and test datasets
print(dim(loan_train))
print(dim(loan_test))

# Group by 'LoanApproved' in the training set to check class distribution
classes_breakdown_train = loan_train |> group_by(LoanApproved) |> 
  summarise(count = n()) |> 
  mutate(percentage_train = count / sum(count) * 100)

# Print the class breakdown in the training set
print(classes_breakdown_train)

# Group by 'LoanApproved' in the test set to check class distribution
classes_breakdown_test = loan_test |> group_by(LoanApproved) |> 
  summarise(count = n()) |> 
  mutate(percentage_test = count / sum(count) * 100)

# Print the class breakdown in the test set
print(classes_breakdown_test)

# Extract the names of numeric columns from the training dataset
numeric_cols <- loan_train |> 
  select(where(is.numeric)) |> 
  colnames()

# Define custom colors for the LoanApproved values (1 = approved, 0 = not approved)
loan_approval_colors <- c("1" = "#A8E6CE", "0" = "#A7C6ED")

# Generate boxplots for each numeric column by 'LoanApproved' category
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = "LoanApproved", y = col, fill = "LoanApproved")) +
      geom_boxplot() +
      labs(title = paste("Boxplot of", col), 
           x = "Loan Approved", 
           y = col) + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Title formatting
        axis.title.x = element_text(size = 8),  # X-axis title formatting
        axis.title.y = element_text(size = 8)   # Y-axis title formatting
      )
  )
}

# Generate density plots for each numeric column by 'LoanApproved' category
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill = 'LoanApproved')) +
      geom_density(alpha = 0.5) +
      labs(title = paste("Density Plot of", col), x = col, y = "Density") +
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Title formatting
        axis.title.x = element_text(size = 8),  # X-axis title formatting
        axis.title.y = element_text(size = 8)   # Y-axis title formatting
      )
  )
}

# Extract the names of categorical columns, excluding 'LoanApproved'
categorical_cols <- loan_train %>%
  select(where(is.factor), -LoanApproved) %>%
  colnames()

# Generate bar plots for each categorical column by 'LoanApproved' category
for (col in categorical_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill = "LoanApproved")) +
      geom_bar(position = "fill") +
      labs(title = paste("Distribution of", col), 
           y = "Proportion") + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Title formatting
        axis.title.x = element_text(size = 8),  # X-axis title formatting
        axis.title.y = element_text(size = 8)   # Y-axis title formatting
      )
  )
}

# Exclude specific columns (InterestRate, BaseInterestRate) from the training and test sets
exclude_cols = c("InterestRate", "BaseInterestRate")
loan_train <- loan_train %>% select(-all_of(exclude_cols))
loan_test <- loan_test %>% select(-all_of(exclude_cols))

# Train a decision tree model using the 'LoanApproved' column as the target
tree_model <- rpart(LoanApproved ~ ., data = loan_train, method = "class")

# Plot the decision tree
rpart.plot(tree_model, type = 0, cex = 0.5)

# Predict the outcomes for the test dataset using the decision tree model
pred_tm <- predict(tree_model, newdata = loan_test, type = "class")

# Generate a confusion matrix to evaluate the model's performance on the test set
conf_mat = confusionMatrix(pred_tm, as.factor(loan_test$LoanApproved), positive = "1")

# Print the confusion matrix
print(conf_mat)
