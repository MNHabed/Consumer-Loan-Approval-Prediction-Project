# Load necessary libraries for data manipulation, visualization, and modeling
library(tidyverse)     # For data wrangling and visualization
library(caret)         # For machine learning and model evaluation
library(rpart)         # For building decision trees
library(rpart.plot)    # For visualizing decision trees
library(ipred)         # For advanced tree models

# Load dataset and exclude certain columns (1st and 36th columns)
loan <- read.csv("/Users/navr/Desktop/Advanced Data Analytics/archive/Outliers_Project/Final R/Loan.csv", 
                 stringsAsFactors = TRUE)[,c(-1,-36)]

# Filter rows where the loan purpose is "Education"
loan <- loan %>% filter(loan$LoanPurpose == "Education")

# Remove the 18th column from the dataset
loan <- loan[,-18]

# Display the first few rows to inspect the dataset
head(loan)

# Show the structure of the dataset to understand data types and column names
str(loan)

# Provide summary statistics of the dataset to check basic descriptive statistics
summary(loan)


# Convert columns to factor data type (categorical variables)
loan$LoanApproved <- as.factor(loan$LoanApproved)
loan$BankruptcyHistory <- as.factor(loan$BankruptcyHistory)
loan$PreviousLoanDefaults <- as.factor(loan$PreviousLoanDefaults)

# Display the updated structure of the dataset after converting to factors
str(loan)

# Provide updated summary statistics for the dataset after the conversion
summary(loan)


# Calculate the class distribution of 'LoanApproved' (number of approved vs. not approved)
classes_breakdown = loan |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage = count / sum(count) * 100)

# Print the class distribution (both count and percentage of loan approvals)
print(classes_breakdown)


# Set a random seed for reproducibility when splitting data
set.seed(123)

# Get the total number of observations in the dataset
total_obs <- dim(loan)[1]

# Define the training set size as 70% of the total observations
train_size <- floor(0.70 * total_obs)

# Randomly select 70% of the data for training
loan_train <- sample_n(loan, train_size)

# The remaining 30% will be used for testing
loan_test <- anti_join(loan, loan_train)

# Print the dimensions (number of rows and columns) of the training and test datasets
print(dim(loan_train)) 
print(dim(loan_test))


# Check class distribution in the training set (LoanApproved)
classes_breakdown_train = loan_train |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage_train = count / sum(count) * 100)

# Print the class distribution in the training set
print(classes_breakdown_train) 

# Check class distribution in the test set (LoanApproved)
classes_breakdown_test = loan_test |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage_test = count / sum(count) * 100)

# Print the class distribution in the test set
print(classes_breakdown_test) 


# Extract the names of numeric columns from the training dataset
numeric_cols <- loan_train |> 
  select(where(is.numeric)) |> 
  colnames()

# Define custom colors for the LoanApproved classes (1 = approved, 0 = not approved)
loan_approval_colors <- c("1" = "#A8E6CE", "0" = "#A7C6ED")

# Generate boxplots for each numeric column, comparing the distribution by LoanApproved status
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = "LoanApproved", y = col, fill = "LoanApproved")) +
      geom_boxplot() +
      labs(title = paste("Boxplot of", col), 
           x = "Loan Approved", 
           y = col)  + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered title
        axis.title.x = element_text(size = 8),  # Smaller X-axis title
        axis.title.y = element_text(size = 8)   # Smaller Y-axis title
      )
  )
}


# Generate density plots for each numeric column, colored by LoanApproved status
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill = 'LoanApproved')) +
      geom_density(alpha = 0.5) +
      labs(title = paste("Density Plot of", col), 
           x = col, 
           y = "Density") +
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered title
        axis.title.x = element_text(size = 8),  # Smaller X-axis title
        axis.title.y = element_text(size = 8)   # Smaller Y-axis title
      )
  )
}


# Extract the names of categorical columns, excluding LoanApproved
categorical_cols <- loan_train |>
  select(where(is.factor), -LoanApproved) |>
  colnames()

# Generate bar plots for each categorical column, comparing the distribution by LoanApproved status
for (col in categorical_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill = "LoanApproved")) +
      geom_bar(position = "fill") +  # Proportion-based bars
      labs(title = paste("Distribution of", col), 
           y = "Proportion") + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered title
        axis.title.x = element_text(size = 8),  # Smaller X-axis title
        axis.title.y = element_text(size = 8)   # Smaller Y-axis title
      )
  )
}


# Exclude specific columns from the training and test datasets
exclude_cols = c("InterestRate", "BaseInterestRate")
loan_train <- loan_train %>% select(-all_of(exclude_cols))
loan_test <- loan_test %>% select(-all_of(exclude_cols))

# Build a decision tree model using 'LoanApproved' as the target variable
tree_model <- rpart(LoanApproved ~ ., data = loan_train, method = "class")

# Visualize the decision tree
rpart.plot(tree_model, type = 0, cex = 0.5)

# Predict the loan approval status for the test set using the trained decision tree
pred_tm <- predict(tree_model, newdata = loan_test, type = "class")

# Generate a confusion matrix to evaluate the model performance on the test set
conf_mat = confusionMatrix(pred_tm, as.factor(loan_test$LoanApproved), positive = "1")

# Print the confusion matrix
print(conf_mat)
