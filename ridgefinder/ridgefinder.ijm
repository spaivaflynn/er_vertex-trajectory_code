
function ridgefinder(input,output,filename) { 
// opens file, runs ridge detection, saves results and closes everything
	open(input + filename)
	run("8-bit");
	saveAs("png", output + filename);
//	run("Ridge Detection", "line_width=50 high_contrast=230 low_contrast=87 extend_line show_junction_points displayresults add_to_manager method_for_overlap_resolution=NONE sigma=20 lower_threshold=0 upper_threshold=0.01 minimum_line_length=25 maximum=0");
//	saveAs("results", output+filename+".csv");
//	
//setBatchMode(true); 
//list = getFileList(input);
//for (i = 0; i < list.length; i++){
//        ridgefinder(input,output,list[i])
//}
//setBatchMode(false);
	
input = "/Users/sflynn/Ridgefinding-for-Jeff/test_images/";
output = "/Users/sflynn/Ridgefinding-for-Jeff/results/";
filename = "1.png";

ridgefinder(input,output,filename)