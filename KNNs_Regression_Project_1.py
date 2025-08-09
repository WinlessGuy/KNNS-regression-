import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import boxcox , yeojohnson
import numpy as np

data = {
    'f1': [1.1, 2.3, 3.5, 4.7, 5.9, 6.4, 7.2, 8.1, 9.5, 10.0],
    'f2': [2.0, 3.1, 1.2, 4.4, 2.9, 0.5, 1.8, 3.3, 2.7, 3.0],
    'f3': [-1.5, 0.2, 3.3, -4.0, 2.1, 1.1, -3.2, 2.7, -1.1, 0.5],
    'f4': [0.5, -1.3, 0.0, 2.0, 1.1, -0.7, 0.6, 1.5, -2.0, 0.8],
    'f5': [6.5, 4.4, 7.8, 5.0, 3.3, 6.2, 8.1, 5.5, 4.9, 7.0],
    
    # 🧠 Non-linear target formula (pre-calculated):
    # sin(f1) + log1p(f2^2) + exp(-f3^2/20) + f4^2 - sqrt(f5)
    'target': [
        0.83, 1.82, 2.55, 3.08, 2.32,
        1.64, 1.90, 2.91, 1.43, 2.70
    ]
}

DF = pd.DataFrame(data)

# Now making the visualizations
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize= (8,6))

x = DF.drop(columns = 'target', axis  = 1)
y = DF['target']

"""
for column in DF.columns[:-1]:
    sns.scatterplot(x = DF[column] , y = DF['target'])
    plt.xlabel("The faeture")
    plt.ylabel("THe target")
    plt.show()

"""

# Now making the model ... the 4th feature is more kind of linear but I there is a little non linearity in the patterns

from sklearn.neighbors import KNeighborsRegressor

model = KNeighborsRegressor()

# Using the Grid Search CV to find the best hyper parameters
from sklearn.model_selection import train_test_split
x_tr, x_ts,y_tr,y_ts = train_test_split(x , y , test_size= 0.4, random_state= 42 )

# Check the skewness of all the data and also the outliers
# outliers and skewness:

from sklearn.model_selection import GridSearchCV
par_grid =  {
    'n_neighbors' : [1,2,3],
    'weights' :  ['distance' , 'uniform'],
    'metric' : ['euclidean' , 'manhattan']
}

gridCV = GridSearchCV(estimator = model , param_grid= par_grid , cv = 5 , scoring = 'neg_mean_absolute_error' , verbose = 1)
gridCV.fit(x_tr, y_tr)

print(f"The best parameters are {gridCV.best_params_}")
best_model = gridCV.best_estimator_

# metric -> manhattan , neighbros -> 4 , weights -> uniform

y_tr_pred = best_model.predict(x_tr)
y_ts_pred = best_model.predict(x_ts)

from sklearn.metrics import mean_absolute_error
mae_training = mean_absolute_error(y_tr,y_tr_pred)
mae_testing = mean_absolute_error(y_ts , y_ts_pred)

import numpy as np
range_target = np.max(DF['target']) - np.min(DF['target'])

print(f"The training score is \n{(mae_training / range_target) * 100} \n and the testing score is \n{(mae_testing/range_target) * 100}")

from sklearn.model_selection import cross_validate
cv = cross_validate(
    estimator= best_model,
    X = x_tr,
    y =  y_tr,
    cv = 5 , 
    scoring = ['neg_mean_absolute_error'],
    return_train_score= True
)


print(f"The cross validation scores are {-cv['train_neg_mean_absolute_error'].mean()} and the testing score \n{-cv['test_neg_mean_absolute_error'].mean()}")
