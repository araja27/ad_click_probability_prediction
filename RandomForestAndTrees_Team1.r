# Decision Trees, Bagging, Random Forests

# First we will just do a quick look at the cleaned data

# Load the data

load("Team1MLProjectData_v2.RData",verbose=T)

source("LogLoss.r")

set.seed(33)


# Look at the dimensions 

nTrain <- nrow(TrainDF)

nVal <- nrow(ValDF)

nVar <- ncol(TrainDF)-1

nTrain
nVal
nVar
names(TrainDF)
head(TrainDF)


# The above checks match the dimensions from the cleaned data


# VERIFICATIONS COMPLETE

# Start modeling now


# Step 1: Create the smaller datasets to use less memory / for initial testing

Train <- TrainDF[1:100000,]

Val <- ValDF[1:100000,]

dim(Train)
dim(Val)


# Find the probability that an ad was clicked on from the training dataset

click_prob <- mean(TrainDF$click=="1")

click_prob


# Remove large objects from the datasets because of R's 16 GB memory limit

rm(TrainDF, ValDF)
gc()



# Step 2: Look at the number of categories for each of the predictors

# This is important because the tree package only allows up to 32 categories
# and the randomforest package only allows up to 53

num_categories <- sapply(Train,nlevels)
num_categories


# Find the predictors that have >32 categories

num_categories[num_categories > 32]


# Store the names of the 6 predictors that need to be modified

modify_predictors <- names(num_categories[num_categories > 32])

modify_predictors
length(modify_predictors)



# Step 3: Reduce the categories for the 6 predictors


retained_categories <- list()

for(Var in modify_predictors) {
  
  Freq <- sort(table(Train[[Var]]),decreasing=T)
  
  Freq <- Freq[names(Freq)!="Other" & Freq>0]
  
  retained_categories[[Var]] <- head(names(Freq),31)
  
  NewLevels <- levels(Train[[Var]])
  
  NewLevels[!(NewLevels %in% retained_categories[[Var]])] <- "Other"
  
  levels(Train[[Var]]) <- NewLevels
  levels(Val[[Var]]) <- NewLevels
}



# Now we will check the number of categories for the 6 predictors again

new_category_amounts <- sapply(Train, nlevels)

new_category_amounts
max(new_category_amounts)

new_category_amounts[new_category_amounts > 32]


# Step 4: Calculate the baseline log loss

# Use LogLoss.r code

Probs <- rep(click_prob,nrow(Val))


baseline_log_loss <- LogLoss(Probs,as.character(Val$click))

baseline_log_loss

# This result slightly differs from the baseline log loss on the full

# validation dataset since we are only using 100,000 validation observations





# Step 5: Fit the initial decision tree model


suppressWarnings(if(!require("tree")) { install.packages("tree"); require("tree") })


# Fit initial classification tree

tc <- tree.control(nrow(Train))

out <- tree(click ~ .,data=Train,control=tc)

summary(out)
summary(out)$size

Probs <- predict(out,newdata=Val,type="vector")

head(Probs)

decision_tree_log_loss <- LogLoss(Probs[,"1"],as.character(Val$click))

decision_tree_log_loss

c(baseline_log_loss,decision_tree_log_loss)



# Hyperparameter tuning for Decision Tree


parameters <- data.frame(
  minsize=c(10,10,10,10,20,50),
  mincut=c(5,5,5,5,10,25),
  mindev=c(0.01,0.001,0.0005,0.0001,0.0001,0.0001)
)

parameters


parameters$NNodes <- rep(NA,nrow(parameters))
parameters$LogLoss <- rep(NA,nrow(parameters))

for(i in 1:nrow(parameters)) {
  
  tc <- tree.control(nrow(Train),
                     minsize=parameters$minsize[i],
                     mincut=parameters$mincut[i],
                     mindev=parameters$mindev[i])
  
  out_test <- tree(click ~ .,data=Train,control=tc)
  
  parameters$NNodes[i] <- summary(out_test)$size
  
  Probs <- predict(out_test,newdata=Val,type="vector")
  
  parameters$LogLoss[i] <- LogLoss(Probs[,"1"],as.character(Val$click))
  
  print(parameters[i,])
}

parameters

best_parameters <- which.min(parameters$LogLoss)

parameters[best_parameters,]



# Fit the best decision tree


tc_best_tree <- tree.control(nrow(Train),
                             minsize=parameters$minsize[best_parameters],
                             mincut=parameters$mincut[best_parameters],
                             mindev=parameters$mindev[best_parameters])

out_best_tree <- tree(click ~ .,data=Train,control=tc_best_tree)

summary(out_best_tree)

MaxNodes <- summary(out_best_tree)$size

MaxNodes


Probs <- predict(out_best_tree,newdata=Val,type="vector")

best_tree_log_loss <- LogLoss(Probs[,"1"],as.character(Val$click))

best_tree_log_loss





# BAGGING --------------------------------

if(!require("randomForest")) { install.packages("randomForest"); require("randomForest") }


out_bag <- randomForest(click ~ ., data = Train, mtry = nVar, ntree = 50, maxnodes = 26)

# Use all 19 predictors (bagging)

# Start with 50 trees

# Predicted Probabilities

Probs <- predict(out_bag, newdata = Val, type = "prob")

head(Probs)


# Find the log loss

bagging_log_loss <- LogLoss(Probs[,"1"],as.character(Val$click))

bagging_log_loss



# Classification bagging parameter tuning


bagging_parameters <- data.frame(
  ntree=c(100,100,100),
  maxnodes=c(100,500,1000)
)

# Additional tested parameters:

#ntree=c(50,50,50,100,100,100,200,200,200),
#maxnodes=c(5000,10000,15000,5000,10000,15000,5000,10000,15000)

bagging_parameters


bagging_parameters$LogLoss <- rep(NA,nrow(bagging_parameters))

for(i in 1:nrow(bagging_parameters)) {
  
  out_bag <- randomForest(click ~ .,data=Train,
                          mtry=nVar,
                          ntree=bagging_parameters$ntree[i],
                          maxnodes=bagging_parameters$maxnodes[i])
  
  Probs <- predict(out_bag,newdata=Val,type="prob")
  
  bagging_parameters$LogLoss[i] <- LogLoss(Probs[,"1"],as.character(Val$click))
  
  print(bagging_parameters[i,])
}

bagging_parameters

best_bagging <- which.min(bagging_parameters$LogLoss)

bagging_parameters[best_bagging,]





# Regression bagging initial test

train_reg <- Train

train_reg$click <- ifelse(train_reg$click=="1",1,0)

out_bag_reg <- randomForest(click ~ .,data=train_reg,
                            mtry=nVar,ntree=50,maxnodes=26)

ypred <- predict(out_bag_reg,newdata=Val)

summary(ypred)

bagging_reg_log_loss <- LogLoss(ypred,as.character(Val$click))

bagging_reg_log_loss

c(baseline_log_loss,best_tree_log_loss,bagging_reg_log_loss)





# Regression bagging parameter tuning


bagging_reg_params <- data.frame(
  ntree=c(100,100,100),
  maxnodes=c(100,500,1000)
)

bagging_reg_params

# Additional parameters tested:

#ntree=c(50,50,50,50,100,100,100,100,200,200,200,200),
#maxnodes=c(26,50,100,200,26,50,100,200,26,50,100,200)


bagging_reg_params$LogLoss <- rep(NA,nrow(bagging_reg_params))

for(i in 1:nrow(bagging_reg_params)) {
  
  out_bag_reg <- randomForest(click ~ .,data=train_reg,
                              mtry=nVar,
                              ntree=bagging_reg_params$ntree[i],
                              maxnodes=bagging_reg_params$maxnodes[i])
  
  ypred <- predict(out_bag_reg,newdata=Val)
  
  bagging_reg_params$LogLoss[i] <- LogLoss(ypred,as.character(Val$click))
  
  print(bagging_reg_params[i,])
}

bagging_reg_params



best_bagging_reg <- which.min(bagging_reg_params$LogLoss)

bagging_reg_params[best_bagging_reg,]






# RANDOM FOREST ------------------------


# Classification based random forest --> start with sqrt(predictors) for mtry

if(!require("randomForest")) { install.packages("randomForest"); require("randomForest") }


# Initial test

out_rf <- randomForest(click ~ ., data=Train, mtry=floor(sqrt(nVar)),
                       ntree=50,maxnodes=26)


# Predicted Probabilities

Probs <- predict(out_rf, newdata = Val, type = "prob")

head(Probs)


# Find the log loss

rf_log_loss <- LogLoss(Probs[,"1"],as.character(Val$click))

rf_log_loss

c(baseline_log_loss,best_tree_log_loss,rf_log_loss)




# Classification random forest parameter tuning

rf_params <- data.frame(
  ntree=c(100,100,100),
  maxnodes=c(100,500,1000)
)

rf_params

# Additional tested parameters

# mtry=c(4,4,4,4,4,4,
#        8,8,8,8,8,8,
#        12,12,12,12,12,12),
# 
# ntree=c(50,50,100,100,200,200,
#         50,50,100,100,200,200,
#         50,50,100,100,200,200),
# 
# maxnodes=c(5000,10000,5000,10000,5000,10000,
#            5000,10000,5000,10000,5000,10000,
#            5000,10000,5000,10000,5000,10000)


rf_params$LogLoss <- rep(NA,nrow(rf_params))

for(i in 1:nrow(rf_params)) {
  
  out_rf <- randomForest(click ~ .,data=Train,
                         mtry=floor(sqrt(nVar)),
                         ntree=rf_params$ntree[i],
                         maxnodes=rf_params$maxnodes[i])
  
  Probs <- predict(out_rf,newdata=Val,type="prob")
  
  rf_params$LogLoss[i] <- LogLoss(Probs[,"1"],as.character(Val$click))
  
  print(rf_params[i,])
}

rf_params


best_rf <- which.min(rf_params$LogLoss)

rf_params[best_rf,]




# Regression random forest initial test

train_reg_rf <- Train

train_reg_rf$click <- ifelse(train_reg_rf$click=="1",1,0)

out_rf_reg <- randomForest(click ~ .,data=train_reg_rf,
                           mtry=floor(nVar/3),ntree=50,maxnodes=26)

ypred <- predict(out_rf_reg,newdata=Val)

summary(ypred)

rf_reg_log_loss <- LogLoss(ypred,as.character(Val$click))

rf_reg_log_loss

c(baseline_log_loss,best_tree_log_loss,bagging_reg_log_loss,rf_reg_log_loss)





# Regression random forest parameter tuning

rf_params_reg <- data.frame(
  ntree=c(100,100,100),
  maxnodes=c(100,500,1000)
)

rf_params_reg

# Additional tested parameters:
# mtry=c(4,4,4,4,4,4,
#        6,6,6,6,6,6,
#        10,10,10,10,10,10),
# 
# ntree=c(50,50,100,100,200,200,
#         50,50,100,100,200,200,
#         50,50,100,100,200,200),
# 
# maxnodes=c(100,200,100,200,100,200,
#            100,200,100,200,100,200,
#            100,200,100,200,100,200)


rf_params_reg$LogLoss <- rep(NA,nrow(rf_params_reg))

set.seed(33)

for(i in 1:nrow(rf_params_reg)) {
  
  out_rf_reg <- randomForest(click ~ .,data=train_reg_rf,
                             mtry=floor(nVar/3),
                             ntree=rf_params_reg$ntree[i],
                             maxnodes=rf_params_reg$maxnodes[i])
  
  ypred <- predict(out_rf_reg,newdata=Val)
  
  rf_params_reg$LogLoss[i] <- LogLoss(ypred,as.character(Val$click))
  
  if(i==which.min(rf_params_reg$LogLoss)) BestRF <- out_rf_reg
  
  print(rf_params_reg[i,])
}

rf_params_reg


best_rf_reg <- which.min(rf_params_reg$LogLoss)

rf_params_reg[best_rf_reg,]

TrainLevels <- lapply(Train[,-1],levels)

save(BestRF,TrainLevels,retained_categories,modify_predictors,
     file="Team1RFModel.RData")

# Compare model performance 

c(Baseline = baseline_log_loss,
  Classification_Tree = best_tree_log_loss,
  Classification_Bagging = bagging_parameters$LogLoss[best_bagging],
  Regression_Bagging = bagging_reg_params$LogLoss[best_bagging_reg],
  Classification_RF = rf_params$LogLoss[best_rf],
  Regression_RF = rf_params_reg$LogLoss[best_rf_reg])

 # Results:
 
#Baseline         Classification_Tree       Classification_Bagging 
#0.4561719              0.4246912                 2.2994626 

#Regression_Bagging     Classification_RF          Regression_RF 
#0.4129639                  2.3200291                    0.4113939