if [ $2 -eq 1 ]; then
    python run_inference.py --algorithm $1
elif [ $2 -eq 2 ]; then
    python run_inference.py --algorithm $1 --dataset theblackcat102/ADL_Final_25W_part2_with_cost
else
    echo "Invalid argument: $2"
fi