#include <bits/stdc++.h>
#define int long long int
#define cyes cout << "YES"<<endl 
#define cno  cout << "NO"<<endl 
#define all(x) x.begin(), x.end()
#define vecin(name, len) vector<int> name(len); for (auto &_ : name) cin >> _;
#define vecout(v) for (auto _ : v) cout << _ << " "; cout << endl;
#define pb push_back
#define pii pair<int, int>
#define vi vector<int>
#define vvi vector<vector<int>>
#define vpii vector<pair<int, int>>
using namespace std;

int maximum(int l, int r, vi& a) {
    if(l>r) return INT_MIN;
    if(l==r) return a[l];
    int mid = l + (r-l)/2;
    int left = maximum(l,mid,a);
    int right = maximum(mid+1,r,a);
    return max(left,right);
}
void solve() {
    int n;
    cin>>n;
    vecin(a,n);
    int ans = maximum(0,n-1,a);
    cout<<ans<<endl;
}
int32_t main(){
    ios_base::sync_with_stdio(false);
    cin.tie(NULL);
    int t = 1;
    // cin>>t;
    while(t--){
        solve();
    }
    return 0;
}