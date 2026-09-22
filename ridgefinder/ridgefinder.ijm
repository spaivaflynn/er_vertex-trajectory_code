// Run Ridge Detection on all files within a directory
// works best when Fiji isn't interacted with after it starts running otherwise it might miss files

function ridgefinder(input, output, filein, fileout){
	open(input + filein);
	// Ridge Detection parameters
	run("Ridge Detection", "line_width=5 high_contrast=30 low_contrast=7 extend_line show_junction_points displayresults add_to_manager method_for_overlap_resolution=NONE sigma=1.94 lower_threshold=0 upper_threshold=0.68 minimum_line_length=17 maximum=0 stack");
	selectWindow("Results"); // save results and close windows, will not close all windows
	saveAs("results", output + fileout + ".csv");
	close("Summary");
	close("Junctions");
	roiManager("reset");
	run("Clear Results");
	close("*");
}

input = "/Users/sflynn/paper/ridgefinder/images/";// input directory
output = "/Users/sflynn/paper/ridgefinder/results/";// output directory

setBatchMode(true); 
list = getFileList(input); // loop through all files in input directory
for (i = 0; i < list.length; i++){
        ridgefinder(input, output, list[i], list[i]);
        print(list[i]);
}
setBatchMode(false);

close("ROI Manager")
close("Results")
