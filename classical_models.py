"""Prespecified single-target classifiers with fitting-partition-only encoding."""
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF,Matern,ConstantKernel
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
from xgboost import XGBClassifier

NUM=['laser_power_W','welding_speed_mm_s','lens_focal_length_mm']
class Threshold(ClassifierMixin,BaseEstimator):
    def fit(self,X,y):
        p=np.unique(X.laser_power_W.to_numpy());cuts=np.r_[p[0]-1,(p[:-1]+p[1:])/2,p[-1]+1]
        self.cut_=max(cuts,key=lambda c:balanced_accuracy_score(y,X.laser_power_W.to_numpy()>c));self.classes_=np.array([0,1]);self.probs_=[]
        h=self.predict(X)
        for region in [0,1]:self.probs_.append((np.asarray(y)[h==region].sum()+.5)/((h==region).sum()+1))
        return self
    def predict(self,X):return (X.laser_power_W.to_numpy()>self.cut_).astype(int)
    def predict_proba(self,X):
        p=np.asarray(self.probs_)[self.predict(X)];return np.c_[1-p,p]

def pipeline(estimator,scaled=True,interactions=False,energy=False,gas=True):
    cols=NUM+(['line_energy_J_mm'] if energy else [])
    transform=make_pipeline(StandardScaler(),PolynomialFeatures(degree=2,interaction_only=True,include_bias=False),StandardScaler()) if interactions else StandardScaler() if scaled else 'passthrough'
    branches=[('numeric',transform,cols)]
    if gas:branches.append(('gas',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['shielding_gas']))
    return make_pipeline(ColumnTransformer(branches,remainder='drop',sparse_threshold=0),estimator)

C={
 'Classification_Majority':[DummyClassifier(strategy='most_frequent')],
 'Classification_Power_threshold':[Threshold()],
 'Classification_Logistic_L2':[pipeline(LogisticRegression(C=c,class_weight=w,max_iter=3000)) for c in [.1,1,10,100] for w in [None,'balanced']],
 'Classification_Logistic_interactions_L2':[pipeline(LogisticRegression(C=c,class_weight=w,max_iter=3000),interactions=True) for c in [.1,1,10,100] for w in [None,'balanced']],
 'Classification_Logistic_physical_features':[pipeline(LogisticRegression(C=c,max_iter=3000),energy=True) for c in [.1,1,10,100]],
 'Classification_DecisionTree':[pipeline(DecisionTreeClassifier(max_depth=d,min_samples_leaf=l,class_weight='balanced',random_state=42),scaled=False) for d in [2,3,5] for l in [2,4]],
 'Classification_RandomForest':[pipeline(RandomForestClassifier(n_estimators=150,max_depth=d,min_samples_leaf=l,class_weight='balanced',random_state=42,n_jobs=1),scaled=False) for d in [2,4,6] for l in [1,3]],
 'Classification_XGBoost':[pipeline(XGBClassifier(n_estimators=n,max_depth=d,learning_rate=.05,reg_lambda=10,scale_pos_weight=w,n_jobs=1,random_state=42,verbosity=0),scaled=False) for n in [40,100] for d in [1,3] for w in [.3,1]],
 'Classification_SVM':[pipeline(SVC(C=c,kernel=k,gamma='scale',class_weight='balanced')) for c in [.1,1,10,100] for k in ['linear','rbf']],
 'Classification_GaussianProcess':[pipeline(GaussianProcessClassifier(kernel=ConstantKernel(a)*k(length_scale=l),optimizer=None,random_state=42)) for a in [1,4] for k in [RBF,Matern] for l in [.5,1.5]],
 'Classification_Shallow_ANN':[pipeline(MLPClassifier(hidden_layer_sizes=h,alpha=a,solver='lbfgs',max_iter=1000,random_state=42)) for h in [(8,),(16,8)] for a in [.01,1,10]],
 'Ablation_Logistic_L2_no_gas':[pipeline(LogisticRegression(C=c,class_weight=w,max_iter=3000),gas=False) for c in [.1,1,10,100] for w in [None,'balanced']]
}
def probs(estimator,x):return estimator.predict_proba(x)[:,1] if hasattr(estimator,'predict_proba') else expit(estimator.decision_function(x))

