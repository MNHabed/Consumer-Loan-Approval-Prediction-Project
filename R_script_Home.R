# Load necessary libraries for data manipulation, visualization, and modeling
library(tidyverse)     # For data wrangling, data visualization, and data manipulation functions
library(caret)         # For machine learning algorithms and model evaluation (like confusion matrices)
library(rpart)         # For decision tree model building
library(rpart.plot)    # For plotting decision trees
library(ipred)         # For advanced tree-based models and bagging techniques


# Load the loan dataset and remove unnecessary columns (1st and 36th columns)
loan <- read.csv("/Users/navr/Desktop/Advanced Data Analytics/archive/Outliers_Project/Final R/Loan.csv", stringsAsFactors = TRUE)[,c(-1,-36)]

# Filter the dataset to include only loans for "Home" purposes
loan <- loan %>% filter(loan$LoanPurpose == "Home")

# Remove the 18th column from the dataset (presumably irrelevant for modeling)
loan <- loan[,-18]

# Display the first few rows of the dataset to get a quick look at the data
head(loan)

# Check the structure of the dataset (data types, number of columns, etc.)
str(loan)

# Provide summary statistics for the dataset (mean, median, min, max, etc.)
summary(loan)



# Convert important binary/categorical columns to factors for classification modeling
loan$LoanApproved <- as.factor(loan$LoanApproved)
loan$BankruptcyHistory <- as.factor(loan$BankruptcyHistory)
loan$PreviousLoanDefaults <- as.factor(loan$PreviousLoanDefaults)

# Re-check the structure of the dataset after making necessary columns factors
str(loan)

# Provide summary statistics after converting columns to factors
summary(loan)



# Calculate the breakdown of the 'LoanApproved' column (approved vs. not approved) by count and percentage
classes_breakdown = loan |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage = count / sum(count) * 100)

# Print the breakdown of loan approval (including percentages)
print(classes_breakdown)



# Set a seed for reproducibility of random operations
set.seed(123)

# Determine the total number of observations in the dataset
total_obs <- dim(loan)[1]

# Calculate the training set size as 70% of the total observations
train_size <- floor(0.70 * total_obs)

# Randomly sample 70% of the data for training
loan_train <- sample_n(loan, train_size)

# Use the remaining 30% as the test set
loan_test <- anti_join(loan, loan_train)

# Print the dimensions (number of rows and columns) of the training and test sets
print(dim(loan_train)) 
print(dim(loan_test)) 



# Check the class breakdown of 'LoanApproved' in the training set by count and percentage
classes_breakdown_train = loan_train |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage_train = count / sum(count) * 100)

# Print the class breakdown in the training set
print(classes_breakdown_train) 

# Check the class breakdown of 'LoanApproved' in the test set by count and percentage
classes_breakdown_test = loan_test |> group_by(LoanApproved) |> 
  summarise(count = n()) |>
  mutate(percentage_test = count / sum(count) * 100)

# Print the class breakdown in the test set
print(classes_breakdown_test) 



# Extract the names of numeric columns in the training dataset
numeric_cols <- loan_train |> 
  select(where(is.numeric)) |> 
  colnames()

# Define colors for loan approval status (1 for approved, 0 for not approved)
loan_approval_colors <- c("1" = "#A8E6CE", "0" = "#A7C6ED")

# For each numeric column, generate a boxplot to visualize its distribution based on loan approval status
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = "LoanApproved", y = col, fill = "LoanApproved")) +
      geom_boxplot() +
      labs(title = paste("Boxplot of", col), 
           x = "Loan Approved", 
           y = col)  + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered plot title
        axis.title.x = element_text(size = 8),  # Smaller font for x-axis label
        axis.title.y = element_text(size = 8)   # Smaller font for y-axis label
      )
  )
}



# For each numeric column, generate a density plot to visualize the distribution by loan approval status
for (col in numeric_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill= 'LoanApproved')) +
      geom_density(alpha = 0.5) +
      labs(title = paste("Density Plot of", col), x = col, y = "Density") +
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered plot title
        axis.title.x = element_text(size = 8),  # Smaller font for x-axis label
        axis.title.y = element_text(size = 8)   # Smaller font for y-axis label
      )
  )
}



# Extract the names of categorical columns, excluding the 'LoanApproved' target variable
categorical_cols <- loan_train %>%
  select(where(is.factor), -LoanApproved) %>%
  colnames()

# For each categorical column, generate bar plots to visualize its distribution by loan approval status
for (col in categorical_cols) {
  print(
    ggplot(loan_train, aes_string(x = col, fill = "LoanApproved")) +
      geom_bar(position = "fill") +  # Proportion-based bar plot
      labs(title = paste("Distribution of", col), 
           y = "Proportion") + 
      scale_fill_manual(values = loan_approval_colors) +
      theme(
        plot.title = element_text(size = 10, hjust = 0.5),  # Centered plot title
        axis.title.x = element_text(size = 8),  # Smaller font for x-axis label
        axis.title.y = element_text(size = 8)   # Smaller font for y-axis label
      )
  )
}



# Remove specific columns ('InterestRate' and 'BaseInterestRate') from both training and test datasets
exclude_cols = c("InterestRate", "BaseInterestRate")
loan_train <- loan_train %>% select(-all_of(exclude_cols))
loan_test <- loan_test %>% select(-all_of(exclude_cols))

# Build a decision tree model using the training set, with 'LoanApproved' as the target variable
tree_model <- rpart(LoanApproved ~ ., data = loan_train, method = "class")

# Visualize the resulting decision tree
rpart.plot(tree_model, type = 0, cex = 0.5)

# Predict the loan approval status on the test set using the decision tree model
pred_tm <- predict(tree_model, newdata = loan_test, type = "class")

# Evaluate the model by generating a confusion matrix comparing predictions with actual test labels
conf_mat = confusionMatrix(pred_tm, as.factor(loan_test$LoanApproved), positive = "1")

# Print the confusion matrix to see model performance metrics
print(conf_mat)
